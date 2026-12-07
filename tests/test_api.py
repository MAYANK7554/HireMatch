"""REST API tests: real index (built from the sample jobs), fake LLM, no network."""
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from hirematch.api import AgentSessions, create_app
from hirematch.llm import LLMClient

from .conftest import FakeChatClient, text_msg, tool_msg

RESUME = ("Final-year student looking for a Data Analyst internship in Bengaluru. "
          "Skills: Python, SQL, Pandas, Power BI, Excel, statistics.")


@pytest.fixture
def client(matcher):
    with TestClient(create_app(matcher=matcher, serve_site=False)) as c:
        yield c


def test_info_and_health(client, matcher):
    assert client.get("/api/health").json() == {"status": "ok"}
    info = client.get("/api/info").json()
    assert info["jobs"] == len(matcher.jobs)
    assert info["llm_enabled"] is False and info["llm_model"] is None


def test_samples(client):
    samples = client.get("/api/samples").json()
    assert samples and all(s["name"] and s["text"] for s in samples)


def test_match_returns_ranked_jobs_with_scores(client):
    r = client.post("/api/match", json={"text": RESUME, "top_k": 5})
    assert r.status_code == 200
    body = r.json()
    assert "python" in body["profile"]["skills"]
    res = body["results"]
    assert len(res) == 5
    scores = [x["score"] for x in res]
    assert scores == sorted(scores, reverse=True)
    first = res[0]
    assert first["job"]["job_id"] and first["job"]["title"]
    assert set(first["features"]) >= {"semantic", "role", "skills", "location", "experience"}


def test_match_filters(client):
    res = client.post("/api/match", json={"text": RESUME, "top_k": 10, "remote_only": True}).json()["results"]
    assert res and all(x["profile"]["remote"] for x in res)


def test_match_explain_uses_template_without_llm(client):
    res = client.post("/api/match", json={"text": RESUME, "top_k": 2, "explain": True}).json()["results"]
    assert all(x["explanation"] for x in res)


@pytest.mark.parametrize("payload", [
    {"text": "   "},                       # blank
    {"text": RESUME, "top_k": 50},         # too many results
    {"text": RESUME, "top_k": 0},
    {},                                    # missing text
])
def test_match_rejects_bad_input(client, payload):
    assert client.post("/api/match", json=payload).status_code == 422


def test_job_details(client, matcher):
    jid = matcher.jobs[0].job_id
    body = client.get(f"/api/jobs/{jid}").json()
    assert body["job"]["job_id"] == jid and "required_skills" in body["profile"]
    assert client.get("/api/jobs/NOPE").status_code == 404


def test_parse_resume_upload(client):
    ok = client.post("/api/resumes/parse", files={"file": ("cv.txt", RESUME.encode(), "text/plain")})
    assert ok.status_code == 200 and ok.json()["text"].startswith("Final-year")
    empty = client.post("/api/resumes/parse", files={"file": ("cv.txt", b"   ", "text/plain")})
    assert empty.status_code == 422
    wrong = client.post("/api/resumes/parse", files={"file": ("cv.docx", b"x", "application/octet-stream")})
    assert wrong.status_code == 415
    big = client.post("/api/resumes/parse", files={"file": ("cv.txt", b"a" * (5 * 1024 * 1024 + 1), "text/plain")})
    assert big.status_code == 413
    broken = client.post("/api/resumes/parse", files={"file": ("cv.pdf", b"not really a pdf", "application/pdf")})
    assert broken.status_code == 400


def test_eval(client):
    body = client.get("/api/eval").json()
    assert set(body["weights"]) == {"semantic", "role", "skills", "location", "experience"}
    for row in body["rows"]:
        assert 0 <= row["ndcg10"] <= 1


def test_agent_needs_llm(client):
    r = client.post("/api/agent/sessions")
    assert r.status_code == 503 and "LLM" in r.json()["detail"]


def test_agent_chat_with_tools_and_memory(matcher, fake_settings):
    fake = FakeChatClient([
        tool_msg("search_jobs", {"query": "data analyst intern", "remote_only": True}),
        text_msg("Here are some remote data internships."),
        text_msg("The first one is fully remote."),
    ])
    llm = LLMClient(fake_settings, client=fake)
    with TestClient(create_app(matcher=matcher, llm=llm, serve_site=False)) as c:
        sid = c.post("/api/agent/sessions").json()["session_id"]

        r = c.post(f"/api/agent/sessions/{sid}/messages", json={"message": "remote data internships?"}).json()
        assert r["reply"] == "Here are some remote data internships."
        assert [t["name"] for t in r["tool_calls"]] == ["search_jobs"]
        assert r["tool_calls"][0]["arguments"]["remote_only"] is True

        r2 = c.post(f"/api/agent/sessions/{sid}/messages", json={"message": "tell me about the first"}).json()
        assert r2["reply"] == "The first one is fully remote." and r2["tool_calls"] == []
        # memory: the third LLM call saw the whole first turn (question, tool call, tool result, answer)
        roles = [m["role"] for m in fake.calls[-1]["messages"]]
        assert roles == ["system", "user", "assistant", "tool", "assistant", "user"]

        assert c.post(f"/api/agent/sessions/{sid}/messages", json={"message": ""}).status_code == 422
        assert c.delete(f"/api/agent/sessions/{sid}").status_code == 204
        assert c.post(f"/api/agent/sessions/{sid}/messages", json={"message": "hi"}).status_code == 404


def test_agent_resume_upload(matcher, fake_settings):
    llm = LLMClient(fake_settings, client=FakeChatClient([]))
    with TestClient(create_app(matcher=matcher, llm=llm, serve_site=False)) as c:
        sid = c.post("/api/agent/sessions").json()["session_id"]
        r = c.post(f"/api/agent/sessions/{sid}/resume", files={"file": ("cv.txt", RESUME.encode(), "text/plain")})
        assert r.status_code == 200 and "python" in r.json()["profile"]["skills"]
        assert c.post("/api/agent/sessions/nope/resume",
                      files={"file": ("cv.txt", RESUME.encode(), "text/plain")}).status_code == 404


def test_no_index_gives_clear_error(tmp_path, monkeypatch):
    monkeypatch.setenv("INDEX_DIR", str(tmp_path / "missing"))
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    with TestClient(create_app(serve_site=False)) as c:
        assert c.get("/api/health").json() == {"status": "no_index"}
        r = c.post("/api/match", json={"text": RESUME})
        assert r.status_code == 503 and "hirematch build" in r.json()["detail"]


def test_old_chats_are_dropped():
    s = AgentSessions(max_sessions=2)
    a, b, c = (s.create(object()) for _ in range(3))
    with pytest.raises(HTTPException):
        s.get(a)          # oldest dropped
    assert s.get(b) and s.get(c)
