"""Turn messy text (job posts, resumes, search queries) into structured profiles.

Two extractors with the same interface:

* LLMExtractor  - asks the LLM for JSON (validated by Pydantic). Accurate,
                  handles any wording. Results are cached on disk so each job
                  is only sent to the LLM once.
* RuleExtractor - regexes + the skill/city tables. Free, instant, and used
                  as a fallback when no LLM is configured or a call fails.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Protocol

from .config import get_settings
from .geo import find_cities, mentions_remote, normalize_city
from .llm import LLMClient, LLMError
from .schemas import CandidateProfile, Job, JobProfile, Level, coerce_level
from .skills import extract_skills_rules, normalize_skills

log = logging.getLogger(__name__)

PROMPT_VERSION = "v1"  # bump when prompts change, so the cache is invalidated

# --------------------------------------------------------------------------
# Role names
# --------------------------------------------------------------------------
ROLE_KEYWORDS: dict[str, list[str]] = {
    "llm engineer": ["llm engineer", "ai engineer", "genai engineer", "generative ai", "applied ai", "ai agent"],
    "machine learning engineer": ["machine learning engineer", "ml engineer", "mlops", "applied scientist"],
    "data scientist": ["data scientist", "data science"],
    "data analyst": ["data analyst", "business analyst", "analytics", "bi analyst", "mis analyst"],
    "data engineer": ["data engineer", "etl developer", "big data engineer"],
    "backend engineer": ["backend", "back-end", "back end", "server-side", "server side", "api developer", "api engineer"],
    "frontend engineer": ["frontend", "front-end", "front end", "ui developer", "react developer", "web developer"],
    "full stack engineer": ["full stack", "full-stack", "fullstack", "mern", "mean stack"],
    "mobile engineer": ["android", "ios developer", "mobile developer", "mobile engineer", "flutter", "react native"],
    "devops engineer": ["devops", "site reliability", "sre", "cloud engineer", "platform engineer", "infrastructure engineer"],
    "qa engineer": ["qa ", "quality assurance", "test engineer", "sdet", "automation tester", "software tester"],
    "security engineer": ["security engineer", "cyber security", "cybersecurity", "security analyst", "soc analyst"],
    "product designer": ["product designer", "ui/ux", "ux designer", "ui designer", "ux researcher"],
    "product manager": ["product manager", "associate product manager", "apm", "product owner"],
    "software engineer": ["software engineer", "software developer", "sde", "programmer", "developer"],
}


def guess_roles(text: str, limit: int = 3) -> list[str]:
    low = f" {text.lower()} "
    hits: list[tuple[int, str]] = []
    for role, kws in ROLE_KEYWORDS.items():
        positions = [low.find(k) for k in kws if k in low]
        if positions:
            hits.append((min(positions), role))
    hits.sort()
    roles = [r for _, r in hits]
    # "software engineer" is a generic catch-all; drop it if something more specific matched
    if len(roles) > 1 and "software engineer" in roles:
        roles.remove("software engineer")
    return roles[:limit]


_YEARS_PAT = re.compile(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:-\s*\d+\s*)?(?:years?|yrs?)", re.I)


def guess_years(text: str) -> float | None:
    vals = [float(m.group(1)) for m in _YEARS_PAT.finditer(text) if float(m.group(1)) < 40]
    return min(vals) if vals else None


def level_from_years(years: float | None) -> Level:
    if years is None:
        return Level.unknown
    if years < 2:
        return Level.entry
    if years < 5:
        return Level.mid
    if years < 8:
        return Level.senior
    return Level.lead


_INTERN_PAT = re.compile(r"\b(intern|internship|trainee)\b")
_ENTRY_PAT = re.compile(r"\b(fresher|freshers|entry[- ]level|new grad|graduate|junior|0\s*-\s*1 years?)\b")
_SENIOR_PAT = re.compile(r"\b(senior|sr\.?|staff)\b")
# Not plain "manager" or "lead" in running text: "Product Manager" is a mid-level role,
# and descriptions say "work with the manager" / "you will lead the migration".
_LEAD_PAT = re.compile(r"\b(principal|lead|head of|director|vp|vice president|engineering manager)\b")


def title_level(title: str) -> Level:
    """Level words in a short title or headline. Senior is checked before lead: 'Senior Product Manager'."""
    low = title.lower()
    for pat, lvl in ((_INTERN_PAT, Level.intern), (_ENTRY_PAT, Level.entry),
                     (_SENIOR_PAT, Level.senior), (_LEAD_PAT, Level.lead)):
        if pat.search(low):
            return lvl
    return Level.unknown


def guess_level(text: str, years: float | None = None) -> Level:
    """For short text (a title, the top of a resume): level words, else years of experience."""
    lvl = title_level(text)
    return lvl if lvl != Level.unknown else level_from_years(years)


def guess_job_level(title: str, description: str, years: float | None) -> Level:
    """Title words first. In the long description only strong phrases count, since words like
    'lead', 'manager' or 'graduate degree' appear in postings of every level."""
    lvl = title_level(title)
    if lvl != Level.unknown:
        return lvl
    low = description.lower()
    if re.search(r"\binternships?\b", low):
        return Level.intern
    if re.search(r"\b(fresher|freshers|entry[- ]level|new grads?|0\s*-\s*1 years?)\b", low):
        return Level.entry
    return level_from_years(years)


def guess_candidate_level(text: str, years: float | None) -> Level:
    """Resumes mention past internships, so 'intern' alone doesn't mean they want one."""
    low = text.lower()
    is_query = len(low) < 250  # a short search request, not a resume
    if re.search(r"\b(looking for|seeking|want|need)\b[^.\n]{0,30}\binternships?\b", low) or (
        is_query and re.search(r"\b(intern|internship|internships)\b", low)
    ):
        return Level.intern
    if years is not None and years >= 1:
        return level_from_years(years)
    if re.search(r"\b(student|pursuing|fresher|final[- ]year|b\.?tech|undergraduate|entry[- ]level|new grad|junior)\b", low):
        return Level.entry
    lvl = guess_level(low[:300], years)
    return lvl


_NO_REMOTE = re.compile(r"\b(only (looking for )?on-?site|no remote|not open to remote|on-?site only)\b", re.I)


def _job_city(location: str) -> str:
    """'' for remote-only or empty locations, else the canonical city (or cities, comma-separated)."""
    if not location:
        return ""
    cities = find_cities(location)
    if cities:
        return ", ".join(cities)
    return "" if mentions_remote(location) else location.strip().lower()


_NICE_SPLIT = re.compile(r"(nice to have|good to have|bonus|preferred|plus points?|added advantage)", re.I)


# --------------------------------------------------------------------------
# Extractors
# --------------------------------------------------------------------------
class Extractor(Protocol):
    name: str

    def job(self, job: Job) -> JobProfile: ...

    def candidate(self, text: str) -> CandidateProfile: ...


class RuleExtractor:
    name = "rules"

    def job(self, job: Job) -> JobProfile:
        desc = job.description
        parts = _NICE_SPLIT.split(desc, maxsplit=1)
        main = parts[0]
        nice_text = "".join(parts[1:]) if len(parts) > 1 else ""
        required = extract_skills_rules(f"{job.title}\n{main}")
        nice = [s for s in extract_skills_rules(nice_text) if s not in required]
        years = guess_years(main)
        level = coerce_level(job.level_hint)
        if level == Level.unknown:
            level = guess_job_level(job.title, desc, years)
        remote = job.remote if job.remote is not None else mentions_remote(f"{job.location} {job.title} {desc[:400]}")
        roles = guess_roles(job.title) or guess_roles(desc) or ["software engineer"]
        return JobProfile(
            role=roles[0],
            required_skills=required,
            nice_to_have_skills=nice,
            level=level,
            min_years=years,
            location=_job_city(job.location),
            remote=remote,
        )

    def candidate(self, text: str) -> CandidateProfile:
        years = guess_years(text)
        level = guess_candidate_level(text, years)
        cities = find_cities(text)
        return CandidateProfile(
            target_roles=guess_roles(text),
            skills=extract_skills_rules(text),
            level=level,
            years_experience=years,
            preferred_locations=cities[:3],
            open_to_remote=not _NO_REMOTE.search(text),
            summary="",
        )


JOB_SYSTEM = """You extract structured facts from job postings for a job-matching engine.
Rules:
- role: a short, generic role name in lower case (e.g. "backend engineer", "data analyst", "llm engineer").
- required_skills: concrete technical/professional skills the job clearly asks for. Short names ("python", "react", "aws").
- nice_to_have_skills: skills listed as preferred / good to have / bonus.
- level: one of intern, entry, mid, senior, lead, unknown. Freshers / 0-1 years = entry.
- min_years: minimum years of experience asked for, or null.
- location: the main city, or "" if none. remote: true if remote/WFH is allowed, false if on-site only, null if unclear.
Only use facts in the posting. Do not invent skills."""

CANDIDATE_SYSTEM = """You extract structured facts from a resume (or a short job-search request) for a job-matching engine.
Rules:
- target_roles: 1-3 generic role names the person fits or asks for, lower case (e.g. "backend engineer", "data analyst").
- skills: concrete skills the person actually shows (languages, frameworks, tools, methods). Short names.
- level: intern, entry, mid, senior, lead or unknown. Students and freshers = entry, unless they ask for internships (intern).
- years_experience: total professional experience in years, or null. Internships count as fractions.
- preferred_locations: cities they live in or ask for. open_to_remote: false only if they clearly refuse remote.
- summary: one plain sentence describing the person.
Only use facts in the text. Do not invent skills."""


class _DiskCache:
    def __init__(self, path: Path):
        self.path = path
        path.mkdir(parents=True, exist_ok=True)

    def _file(self, key: str) -> Path:
        return self.path / f"{key}.json"

    def get(self, key: str) -> dict | None:
        f = self._file(key)
        if f.exists():
            try:
                return json.loads(f.read_text())
            except json.JSONDecodeError:
                return None
        return None

    def set(self, key: str, value: dict) -> None:
        self._file(key).write_text(json.dumps(value))


class LLMExtractor:
    name = "llm"

    def __init__(self, llm: LLMClient, cache_dir: Path | None = None, fallback: RuleExtractor | None = None):
        self.llm = llm
        self.cache = _DiskCache((cache_dir or get_settings().cache_dir) / "extract")
        self.fallback = fallback or RuleExtractor()

    def _key(self, kind: str, text: str) -> str:
        h = hashlib.sha256(f"{PROMPT_VERSION}|{self.llm.model}|{kind}|{text}".encode()).hexdigest()
        return h[:32]

    def job(self, job: Job) -> JobProfile:
        text = f"TITLE: {job.title}\nCOMPANY: {job.company}\nLOCATION: {job.location}\n" \
               f"LEVEL HINT: {job.level_hint}\n\n{job.description[:6000]}"
        key = self._key("job", text)
        if (hit := self.cache.get(key)) is not None:
            return JobProfile.model_validate(hit)
        try:
            prof = self.llm.structured(JOB_SYSTEM, text, JobProfile)
        except LLMError as e:
            log.warning("LLM job extraction failed for %s, using rules: %s", job.job_id, e)
            return self.fallback.job(job)
        prof = _clean_job(prof, job)
        self.cache.set(key, prof.model_dump(mode="json"))
        return prof

    def candidate(self, text: str) -> CandidateProfile:
        text = text[:8000]
        key = self._key("cand", text)
        if (hit := self.cache.get(key)) is not None:
            return CandidateProfile.model_validate(hit)
        try:
            prof = self.llm.structured(CANDIDATE_SYSTEM, text, CandidateProfile)
        except LLMError as e:
            log.warning("LLM resume extraction failed, using rules: %s", e)
            return self.fallback.candidate(text)
        prof = _clean_candidate(prof)
        self.cache.set(key, prof.model_dump(mode="json"))
        return prof


def _clean_job(p: JobProfile, job: Job) -> JobProfile:
    req = normalize_skills(p.required_skills)
    nice = [s for s in normalize_skills(p.nice_to_have_skills) if s not in req]
    remote = p.remote if p.remote is not None else job.remote
    return p.model_copy(update={
        "role": p.role.strip().lower(),
        "required_skills": req,
        "nice_to_have_skills": nice,
        "location": _job_city(p.location) if p.location else _job_city(job.location),
        "remote": remote,
    })


def _clean_candidate(p: CandidateProfile) -> CandidateProfile:
    return p.model_copy(update={
        "target_roles": [r.strip().lower() for r in p.target_roles if r.strip()],
        "skills": normalize_skills(p.skills),
        "preferred_locations": [normalize_city(c) for c in p.preferred_locations if c.strip()],
    })


def get_extractor(mode: str = "auto", llm: LLMClient | None = None) -> Extractor:
    """mode: 'llm', 'rules', or 'auto' (LLM if configured, else rules)."""
    if mode == "rules":
        return RuleExtractor()
    if llm is None and mode in ("auto", "llm"):
        from .llm import get_llm

        llm = get_llm()
    if llm is None:
        if mode == "llm":
            raise LLMError("--extractor llm needs LLM_API_KEY and LLM_MODEL set (see .env.example)")
        return RuleExtractor()
    return LLMExtractor(llm)
