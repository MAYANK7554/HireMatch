"""Stage 4: explain each match in plain words.

The LLM is only given facts our code already computed (matched skills, missing
skills, level, location). It is told to use nothing else, so it can't invent
reasons. Without an LLM, a template writes the same facts as a sentence.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .config import get_settings
from .llm import LLMClient, LLMError
from .schemas import CandidateProfile, MatchResult

EXPLAIN_SYSTEM = """You explain job matches to a job seeker in 1-2 short, plain sentences.
Use ONLY the facts in the JSON you are given. Do not invent skills, numbers or reasons.
Mention the strongest reason it fits and the most important gap, if any. No greetings, no bullet points."""


def match_facts(cand: CandidateProfile, m: MatchResult) -> dict:
    return {
        "job_title": m.job.title,
        "company": m.job.company,
        "match_score_out_of_100": round(m.score * 100),
        "skills_you_have": m.matched_skills,
        "skills_missing": m.missing_skills[:5],
        "job_level": m.profile.level.value,
        "your_level": cand.level.value,
        "job_location": "remote" if m.profile.remote else (m.profile.location or "unknown"),
        "your_locations": cand.preferred_locations,
        "location_fits": m.features.location >= 0.99,
        "level_fits": m.features.experience >= 0.99,
        "role_fits": m.features.role >= 0.99,
    }


def template_explanation(cand: CandidateProfile, m: MatchResult) -> str:
    f = match_facts(cand, m)
    parts = []
    if f["skills_you_have"]:
        parts.append(f"You have {', '.join(f['skills_you_have'][:4])}")
    else:
        parts.append("Similar kind of work to your background")
    if f["skills_missing"]:
        parts.append(f"missing {', '.join(f['skills_missing'][:3])}")
    lvl = "level fits" if f["level_fits"] else f"job is {f['job_level']} level, you look {f['your_level']}"
    loc = "location works" if f["location_fits"] else f"location: {f['job_location']}"
    return f"{'; '.join(parts)}. {lvl.capitalize()}; {loc}."


def _cache_file(llm: LLMClient, facts_json: str, cache_dir: Path | None) -> Path:
    key = hashlib.sha256(f"{llm.model}|{EXPLAIN_SYSTEM}|{facts_json}".encode()).hexdigest()[:32]
    return (cache_dir or get_settings().cache_dir) / "explain" / f"{key}.txt"


def explain(cand: CandidateProfile, m: MatchResult, llm: LLMClient | None, cache_dir: Path | None = None) -> str:
    """LLM explanation (cached on disk, so repeat searches cost no API calls); template if no LLM or it fails."""
    if llm is None:
        return template_explanation(cand, m)
    facts_json = json.dumps(match_facts(cand, m), sort_keys=True)
    f = _cache_file(llm, facts_json, cache_dir)
    if f.exists():
        return f.read_text()
    try:
        text = llm.text(EXPLAIN_SYSTEM, facts_json)
    except LLMError:
        return template_explanation(cand, m)
    if not text:
        return template_explanation(cand, m)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(text)
    return text
