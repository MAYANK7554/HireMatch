import json

from hirematch.agent import JobAgent
from hirematch.llm import LLMClient

from .conftest import FakeChatClient, text_msg, tool_msg


def _agent(matcher, replies, fake_settings):
    fake = FakeChatClient(replies)
    return JobAgent(matcher, LLMClient(fake_settings, client=fake)), fake


def test_agent_calls_search_tool_then_answers(matcher, fake_settings):
    agent, fake = _agent(matcher, [
        tool_msg("search_jobs", {"query": "android developer", "remote_only": True, "top_k": 3}),
        text_msg("Here are 3 remote Android jobs."),
    ], fake_settings)
    reply = agent.ask("find remote android jobs")
    assert reply.text == "Here are 3 remote Android jobs."
    assert [c.name for c in reply.tool_calls] == ["search_jobs"]
    # the tool result was sent back to the model, as real job ids from the index
    tool_result = json.loads(fake.calls[1]["messages"][-1]["content"])
    assert len(tool_result) == 3 and all(r["location"] == "Remote" for r in tool_result)
    assert all(matcher.get_job(r["job_id"]) for r in tool_result)


def test_agent_resume_tools_and_memory(matcher, fake_settings):
    agent, fake = _agent(matcher, [
        tool_msg("match_my_resume", {"top_k": 2}),
        text_msg("Top 2 jobs for you."),
        tool_msg("explain_fit", {"job_id": "J0001"}, call_id="call_2"),
        text_msg("You have react; missing figma."),
    ], fake_settings)
    agent.load_resume("Fresher frontend developer. React, JavaScript, CSS. Bengaluru.")
    agent.ask("best jobs for me?")
    reply = agent.ask("how do I fit J0001?")
    assert reply.tool_calls[0].name == "explain_fit"
    facts = json.loads(fake.calls[-1]["messages"][-1]["content"])
    assert "skills_you_have" in facts and "skills_missing" in facts
    # memory: the second turn's request still contains the first question
    assert any(m.get("content") == "best jobs for me?" for m in fake.calls[-1]["messages"])


def test_agent_handles_bad_tool_input(matcher, fake_settings):
    agent, _ = _agent(matcher, [
        tool_msg("get_job_details", {"job_id": "NOPE"}),
        text_msg("I couldn't find that job."),
    ], fake_settings)
    reply = agent.ask("details for NOPE")
    assert "error" in reply.tool_calls[0].result_preview


def test_agent_needs_resume_for_resume_tools(matcher, fake_settings):
    agent, _ = _agent(matcher, [tool_msg("match_my_resume", {}), text_msg("Please upload your resume.")], fake_settings)
    reply = agent.ask("jobs for me")
    assert "No resume loaded" in reply.tool_calls[0].result_preview
