"""Load job postings from the bundled sample JSON or a real CSV (e.g. from Kaggle)."""
from __future__ import annotations

import html
import json
import re
from pathlib import Path

import pandas as pd

from .config import ROOT
from .schemas import Job

SAMPLE_JOBS = ROOT / "data" / "sample_jobs.json"

# Column names used by common job-posting datasets. The first one present wins.
COLUMN_CANDIDATES = {
    "job_id": ["job_id", "id", "jobid", "job_posting_id", "uniq_id"],
    "title": ["title", "job_title", "jobtitle", "position", "role"],
    "company": ["company_name", "company", "companyname", "employer"],
    "location": ["location", "job_location", "city", "joblocation_address"],
    "remote": ["remote_allowed", "remote", "is_remote", "work_from_home"],
    "level_hint": ["formatted_experience_level", "experience_level", "seniority", "experience", "level"],
    "description": ["description", "job_description", "jobdescription", "job_desc", "details"],
    "skills": ["skills_desc", "skills", "key_skills", "skill"],
    "url": ["url", "job_url", "job_posting_url", "job_link", "link", "apply_link"],
}


def _norm_col(name: str) -> str:
    """'Job Title' / 'job-title' / ' job_title ' -> 'job_title'."""
    return re.sub(r"[\s\-]+", "_", str(name).strip().lower())


def _pick(cols: list[str], options: list[str]) -> str | None:
    low = {_norm_col(c): c for c in cols}
    for o in options:
        if o in low:
            return low[o]
    return None


def _clean(text) -> str:
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    text = re.sub(r"<[^>]+>", " ", str(text))  # strip html tags some datasets keep
    text = html.unescape(text)                 # &amp; -> &, &nbsp; -> space
    return re.sub(r"[ \t]+", " ", text).strip()


def _to_bool(v) -> bool | None:
    if v is None or (isinstance(v, float) and pd.isna(v)) or v == "":
        return None
    s = str(v).strip().lower()
    if s in {"1", "1.0", "true", "yes", "y", "remote"}:
        return True
    if s in {"0", "0.0", "false", "no", "n"}:
        return False
    return None


def _clean_url(v) -> str:
    s = _clean(v)
    return s if s.startswith(("http://", "https://")) else ""  # only real web links, nothing else


def _job_id(v, i: int) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)) or str(v).strip() == "":
        return f"row{i}"
    if isinstance(v, float) and v.is_integer():
        return str(int(v))  # an id column with gaps is read as floats: 77.0 -> "77"
    return str(v).strip()


def load_jobs_csv(path: str | Path, limit: int | None = None, seed: int = 0) -> list[Job]:
    df = pd.read_csv(path, low_memory=False)
    cols = list(df.columns)
    m = {k: _pick(cols, v) for k, v in COLUMN_CANDIDATES.items()}
    if not m["title"] or not m["description"]:
        raise ValueError(f"Couldn't find title/description columns in {path}. Columns: {cols[:30]}")
    df = df.dropna(subset=[m["description"]])
    if limit and len(df) > limit:
        df = df.sample(n=limit, random_state=seed)

    jobs: list[Job] = []
    # to_dict, not itertuples: itertuples renames columns that aren't valid Python names ("Job Title").
    for i, r in enumerate(df.to_dict("records")):
        get = lambda key, r=r: r.get(m[key]) if m[key] else None  # noqa: E731
        desc = _clean(get("description"))
        skills = _clean(get("skills"))
        if skills and skills.lower() not in desc.lower():
            desc = f"{desc}\n\nSkills: {skills}"
        jid = get("job_id")
        jobs.append(Job(
            job_id=_job_id(jid, i),
            title=_clean(get("title")) or "Untitled",
            company=_clean(get("company")),
            location=_clean(get("location")),
            remote=_to_bool(get("remote")),
            level_hint=_clean(get("level_hint")),
            description=desc,
            url=_clean_url(get("url")),
        ))
    return jobs


def load_jobs_json(path: str | Path = SAMPLE_JOBS) -> list[Job]:
    data = json.loads(Path(path).read_text())
    return [Job.model_validate(d) for d in data]


def load_jobs(csv: str | Path | None = None, limit: int | None = None) -> list[Job]:
    if csv:
        return load_jobs_csv(csv, limit=limit)
    jobs = load_jobs_json()
    return jobs[:limit] if limit else jobs
