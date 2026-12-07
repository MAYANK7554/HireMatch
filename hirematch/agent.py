"""A job-search agent: the LLM decides which tools to call, our code does the work.

Tools the LLM can call:
  search_jobs(query, location?, remote_only?, level?, top_k?)
  get_job_details(job_id)
  match_my_resume(top_k?)      - needs a resume loaded into the agent
  explain_fit(job_id)          - facts on how the loaded resume fits one job

The agent keeps the conversation (memory) across turns, so follow-ups like
"what about remote ones?" or "tell me more about the second job" work.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

from .explain import match_facts
from .llm import LLMClient, LLMError, LLMQuotaExceeded
from .pipeline import Matcher
from .schemas import CandidateProfile, MatchResult
from .scoring import compute_features

log = logging.getLogger(__name__)

AGENT_SYSTEM = """You are a job-search assistant for students and early-career people in India.
You have tools to search a jobs database and to compare the user's resume with jobs.
- Always use the tools to find jobs. Never invent jobs, companies, job ids or skills.
- When the user asks for jobs, call search_jobs (or match_my_resume if they mean "jobs for me / my resume").
- Keep answers short: list jobs as "Title - Company (location) [job_id]" with one line on why it fits.
- If a tool returns nothing, say so and suggest loosening the filters."""

TOOLS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "search_jobs",
            "description": "Search job postings by free text (role, skills, etc.), with optional filters.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What to search for, e.g. 'python backend fresher'"},
                    "location": {"type": "string", "description": "City, e.g. 'Bengaluru'. Remote jobs are always included."},
                    "remote_only": {"type": "boolean", "description": "Only remote jobs"},
                    "level": {"type": "string", "enum": ["intern", "entry", "mid", "senior", "lead"]},
                    "top_k": {"type": "integer", "description": "How many results (1-10)", "default": 5},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_job_details",
            "description": "Get the full posting and extracted facts for one job id.",
            "parameters": {"type": "object", "properties": {"job_id": {"type": "string"}}, "required": ["job_id"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "match_my_resume",
            "description": "Find the best jobs for the user's loaded resume, ranked by fit.",
            "parameters": {"type": "object", "properties": {"top_k": {"type": "integer", "default": 5},
                                                            "location": {"type": "string"},
                                                            "remote_only": {"type": "boolean"}}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "explain_fit",
            "description": "Explain how well the user's loaded resume fits one job: skills they have, skills missing, level, location.",
            "parameters": {"type": "object", "properties": {"job_id": {"type": "string"}}, "required": ["job_id"]},
        },
    },
]


def _tool_call_dict(c) -> dict:
    """A tool call to send back to the API, kept exactly as the API returned it.

    Rebuilding it by hand drops provider extras: Gemini 3 models attach a thought signature
    (extra_content) that must come back with the next request, or tool calling fails.
    """
    if hasattr(c, "model_dump"):
        d = c.model_dump(exclude_none=True)
        d.setdefault("type", "function")
        d.setdefault("function", {})["arguments"] = c.function.arguments or "{}"
        return d
    return {"id": c.id, "type": "function",
            "function": {"name": c.function.name, "arguments": c.function.arguments or "{}"}}


def _brief(r: MatchResult) -> dict:
    return {
        "job_id": r.job.job_id,
        "title": r.job.title,
        "company": r.job.company,
        "location": "Remote" if r.profile.remote else r.job.location,
        "level": r.profile.level.value,
        "score": round(r.score, 3),
        "matched_skills": r.matched_skills[:6],
    }


@dataclass
class ToolCallRecord:
    name: str
    arguments: dict
    result_preview: str


@dataclass
class AgentReply:
    text: str
    tool_calls: list[ToolCallRecord] = field(default_factory=list)


class JobAgent:
    def __init__(self, matcher: Matcher, llm: LLMClient, max_steps: int = 6):
        self.matcher = matcher
        self.llm = llm
        self.max_steps = max_steps
        self.resume_text: str | None = None
        self.resume_profile: CandidateProfile | None = None
        self.messages: list[dict] = [{"role": "system", "content": AGENT_SYSTEM}]

    def load_resume(self, text: str) -> CandidateProfile:
        self.resume_text = text
        self.resume_profile = self.matcher.profile(text)
        self.messages.append({"role": "system", "content": "The user has loaded a resume. Summary of it: "
                              + json.dumps(self.resume_profile.model_dump(mode="json"))})
        return self.resume_profile

    # -- tools -------------------------------------------------------------
    def _tool(self, name: str, args: dict) -> Any:
        if name == "search_jobs":
            top_k = max(1, min(int(args.get("top_k") or 5), 10))
            res = self.matcher.search(args.get("query", ""), top_k=top_k, location=args.get("location"),
                                      remote_only=bool(args.get("remote_only")), level=args.get("level"))
            return [_brief(r) for r in res]
        if name == "get_job_details":
            hit = self.matcher.get_job(str(args.get("job_id", "")))
            if not hit:
                return {"error": f"no job with id {args.get('job_id')}"}
            job, prof = hit
            return {"job": job.model_dump(mode="json"), "facts": prof.model_dump(mode="json")}
        if name == "match_my_resume":
            if not self.resume_text:
                return {"error": "No resume loaded. Ask the user to upload one."}
            top_k = max(1, min(int(args.get("top_k") or 5), 10))
            res = self.matcher.match(self.resume_text, profile=self.resume_profile, top_k=top_k,
                                     location=args.get("location"), remote_only=bool(args.get("remote_only")))
            return [_brief(r) for r in res]
        if name == "explain_fit":
            if not self.resume_profile:
                return {"error": "No resume loaded. Ask the user to upload one."}
            hit = self.matcher.get_job(str(args.get("job_id", "")))
            if not hit:
                return {"error": f"no job with id {args.get('job_id')}"}
            job, prof = hit
            feats, matched, missing = compute_features(self.resume_profile, prof, semantic=0.5)
            r = MatchResult(job=job, profile=prof, score=0.0, features=feats, matched_skills=matched, missing_skills=missing)
            facts = match_facts(self.resume_profile, r)
            facts.pop("match_score_out_of_100", None)
            return facts
        return {"error": f"unknown tool {name}"}

    # -- loop --------------------------------------------------------------
    def ask(self, user_text: str) -> AgentReply:
        turn_start = len(self.messages)
        self.messages.append({"role": "user", "content": user_text})
        records: list[ToolCallRecord] = []
        try:
            return self._run_turn(records)
        except LLMError as e:
            # Undo this turn so the history doesn't end on a half-finished tool exchange.
            del self.messages[turn_start:]
            log.warning("agent turn failed: %s", e)
            if isinstance(e, LLMQuotaExceeded):
                text = ("The AI service's usage limit is used up for now, so the agent can't answer. "
                        "Job matching on the first tab still works.")
            else:
                text = f"Sorry, the AI service didn't respond ({str(e)[:160]}). Please try again."
            return AgentReply(text, records)

    def _run_turn(self, records: list[ToolCallRecord]) -> AgentReply:
        for _ in range(self.max_steps):
            msg = self.llm.chat(self.messages, tools=TOOLS)
            calls = getattr(msg, "tool_calls", None) or []
            if not calls:
                text = (msg.content or "").strip()
                self.messages.append({"role": "assistant", "content": text})
                return AgentReply(text, records)
            self.messages.append({
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [_tool_call_dict(c) for c in calls],
            })
            for c in calls:
                try:
                    args = json.loads(c.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                try:
                    result = self._tool(c.function.name, args)
                except Exception as e:  # noqa: BLE001 - report tool errors back to the model
                    log.exception("tool %s failed", c.function.name)
                    result = {"error": str(e)}
                content = json.dumps(result, ensure_ascii=False)
                records.append(ToolCallRecord(c.function.name, args, content[:300]))
                self.messages.append({"role": "tool", "tool_call_id": c.id, "content": content})
        text = "Sorry, I couldn't finish that in time. Try a simpler question."
        self.messages.append({"role": "assistant", "content": text})
        return AgentReply(text, records)
