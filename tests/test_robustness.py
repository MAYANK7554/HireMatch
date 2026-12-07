"""Failure handling: provider errors, quotas, odd CSVs, level guessing, explanation cache."""

import pytest
from openai.types.chat import ChatCompletion

import hirematch.llm as llm_mod
from hirematch.agent import JobAgent
from hirematch.data import load_jobs_csv
from hirematch.explain import explain
from hirematch.extract import RuleExtractor
from hirematch.llm import LLMClient, LLMError, LLMQuotaExceeded, LLMUnavailable
from hirematch.schemas import CandidateProfile, Job, Level

from .conftest import FakeAPIError, FakeChatClient, text_msg

# Shape of Gemini's real "daily free-tier quota used up" error (trimmed).
DAILY_QUOTA = FakeAPIError(429, [{"error": {
    "code": 429, "status": "RESOURCE_EXHAUSTED",
    "message": "You exceeded your current quota. Quota exceeded for metric: generate_content_free_tier_requests, "
               "limit: 20. Generate content requests per day limit exceeded on Free Tier.",
    "details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "72717s"}]}}])


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    slept = []
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: slept.append(s))
    return slept


def test_daily_quota_fails_fast_and_pauses_the_client(fake_settings, no_sleep):
    fake = FakeChatClient([DAILY_QUOTA])
    llm = LLMClient(fake_settings, client=fake)
    with pytest.raises(LLMQuotaExceeded):
        llm.text("sys", "hi")
    assert len(fake.calls) == 1 and no_sleep == []  # no retries, no waiting
    with pytest.raises(LLMQuotaExceeded):
        llm.text("sys", "hi again")                  # paused: doesn't even call the API
    assert len(fake.calls) == 1


def test_short_rate_limit_waits_as_asked_then_succeeds(fake_settings, no_sleep):
    per_minute = FakeAPIError(429, [{"error": {"code": 429, "message": "Requests per minute limit exceeded.",
                                               "details": [{"retryDelay": "7s"}]}}])
    fake = FakeChatClient([per_minute, text_msg("ok")])
    assert LLMClient(fake_settings, client=fake).text("sys", "hi") == "ok"
    assert no_sleep == [7.0]


def test_permanent_errors_are_not_retried(fake_settings, no_sleep):
    # The body mentions "generateContent": an old keyword check matched "rate" inside it and retried.
    not_found = FakeAPIError(404, {"error": {"message": "models/x is not found or not supported for generateContent"}})
    fake = FakeChatClient([not_found])
    with pytest.raises(LLMError):
        LLMClient(fake_settings, client=fake).text("sys", "hi")
    assert len(fake.calls) == 1 and no_sleep == []


def test_outage_pauses_the_client_so_other_calls_fall_back_fast(fake_settings, no_sleep):
    down = FakeAPIError(503, {"error": {"message": "The model is overloaded."}})
    fake = FakeChatClient([down] * 4)
    llm = LLMClient(fake_settings, client=fake)
    with pytest.raises(LLMUnavailable):
        llm.text("sys", "hi")
    assert len(fake.calls) == 4 and no_sleep == [2.0, 4.0, 8.0]
    with pytest.raises(LLMUnavailable):
        llm.text("sys", "next result's explanation")
    assert len(fake.calls) == 4  # paused: no more waiting on a service that is down


def test_timeouts_are_retried_only_once(fake_settings, no_sleep):
    timeout = Exception("Request timed out.")  # openai.APITimeoutError has no status code
    fake = FakeChatClient([timeout, timeout, text_msg("never reached")])
    with pytest.raises(LLMUnavailable):
        LLMClient(fake_settings, client=fake).text("sys", "hi")
    assert len(fake.calls) == 2


def test_total_wait_is_bounded_by_llm_timeout(fake_settings, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(llm_mod.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    fake_settings.llm_timeout = 10
    down = FakeAPIError(503, {"error": {"message": "overloaded"}})
    fake = FakeChatClient([down] * 4)
    with pytest.raises(LLMUnavailable):
        LLMClient(fake_settings, client=fake).text("sys", "hi")
    # waits 2s, then 4s; another 8s would pass the 10s budget, so it gives up after 3 tries
    assert len(fake.calls) == 3 and clock[0] == 6.0
    assert [c["timeout"] for c in fake.calls] == [10.0, 8.0, 4.0]  # each try only gets the time left


def test_unsupported_reasoning_effort_is_dropped(fake_settings):
    fake_settings.llm_reasoning_effort = "low"
    rejected = FakeAPIError(400, {"error": {"message": "Unrecognized request argument: reasoning_effort"}})
    fake = FakeChatClient([rejected, text_msg("ok"), text_msg("ok2")])
    llm = LLMClient(fake_settings, client=fake)
    assert llm.text("sys", "hi") == "ok"
    assert fake.calls[0]["reasoning_effort"] == "low" and "reasoning_effort" not in fake.calls[1]
    llm.text("sys", "again")
    assert "reasoning_effort" not in fake.calls[2]  # remembered


def _tool_call_message(extra):
    cc = ChatCompletion.model_validate({"id": "x", "object": "chat.completion", "created": 0, "model": "m", "choices": [{
        "index": 0, "finish_reason": "tool_calls", "message": {"role": "assistant", "content": None, "tool_calls": [{
            "id": "c1", "type": "function", "function": {"name": "search_jobs", "arguments": '{"query": "python"}'},
            **extra}]}}]})
    return cc.choices[0].message


def test_agent_sends_tool_calls_back_unchanged(matcher, fake_settings):
    # Gemini 3 needs its thought signature (extra_content) returned with the tool call.
    sig = {"extra_content": {"google": {"thought_signature": "SIG"}}}
    fake = FakeChatClient([_tool_call_message(sig), text_msg("done")])
    JobAgent(matcher, LLMClient(fake_settings, client=fake)).ask("python jobs")
    sent = [m for m in fake.calls[1]["messages"] if m.get("tool_calls")][0]["tool_calls"][0]
    assert sent["extra_content"] == sig["extra_content"] and sent["function"]["name"] == "search_jobs"


def test_agent_reports_llm_failure_and_keeps_history_clean(matcher, fake_settings):
    fake = FakeChatClient([DAILY_QUOTA])
    agent = JobAgent(matcher, LLMClient(fake_settings, client=fake))
    before = list(agent.messages)
    reply = agent.ask("find jobs")
    assert "limit" in reply.text and agent.messages == before


def test_job_level_comes_from_title_not_description_words():
    ex = RuleExtractor()
    pm = Job(job_id="1", title="Product Manager - Growth",
             description="Work with the engineering lead and your manager. 2-4 years of experience.")
    assert ex.job(pm).level == Level.mid
    assert ex.job(Job(job_id="2", title="Senior Product Manager", description="Own the roadmap.")).level == Level.senior
    senior_ds = Job(job_id="3", title="Data Scientist", description="5+ years of experience. You will lead projects. Graduate degree preferred.")
    assert ex.job(senior_ds).level == Level.senior
    assert ex.job(Job(job_id="4", title="Backend Developer Intern", description="Python.")).level == Level.intern


def test_csv_loader_handles_real_world_headers(tmp_path):
    f = tmp_path / "jobs.csv"
    f.write_text('Job Title,Company Name,Job Description,Location,Job ID\n'
                 'Backend Dev,Acme,"<p>Python &amp; Django</p>",Pune,\n'
                 'Data Analyst,Beta,SQL and Excel,Remote,77\n')
    jobs = load_jobs_csv(f)
    assert [j.title for j in jobs] == ["Backend Dev", "Data Analyst"]
    assert jobs[0].description == "Python & Django" and jobs[0].company == "Acme"
    assert [j.job_id for j in jobs] == ["row0", "77"]


def test_llm_explanations_are_cached(matcher, fake_settings):
    r = matcher.match("python backend developer in Pune", top_k=1)[0]
    cand = CandidateProfile(skills=["python"])
    fake = FakeChatClient([text_msg("Good fit for your Python.")])
    llm = LLMClient(fake_settings, client=fake)
    assert explain(cand, r, llm, cache_dir=fake_settings.cache_dir) == "Good fit for your Python."
    assert explain(cand, r, llm, cache_dir=fake_settings.cache_dir) == "Good fit for your Python."
    assert len(fake.calls) == 1
    # a failure falls back to the template and is not cached
    fake2 = FakeChatClient([DAILY_QUOTA])
    other = CandidateProfile(skills=["django"], level=Level.senior)  # different facts -> not a cache hit
    out = explain(other, r, LLMClient(fake_settings, client=fake2), cache_dir=fake_settings.cache_dir)
    assert out and out != "Good fit for your Python."
