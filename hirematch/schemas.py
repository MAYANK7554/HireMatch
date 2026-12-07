"""Data models shared across the project.

The LLM is asked to return JSON that fits JobProfile / CandidateProfile.
Pydantic validates it, so bad output is caught (and retried) instead of
silently breaking the ranking code.
"""
from __future__ import annotations

import re
from enum import Enum

from pydantic import BaseModel, Field, field_validator


class Level(str, Enum):
    intern = "intern"
    entry = "entry"      # fresher / 0-1 years
    mid = "mid"          # 2-4 years
    senior = "senior"    # 5-8 years
    lead = "lead"        # 8+ years / manager
    unknown = "unknown"

    @property
    def rank(self) -> int | None:
        order = {"intern": 0, "entry": 1, "mid": 2, "senior": 3, "lead": 4}
        return order.get(self.value)


class Job(BaseModel):
    """A raw job posting, as loaded from a dataset."""

    job_id: str
    title: str
    company: str = ""
    location: str = ""
    remote: bool | None = None
    level_hint: str = ""        # e.g. "Entry level" from the dataset, if any
    description: str
    url: str = ""               # link to the original posting, if the dataset has one

    def text(self) -> str:
        return f"{self.title}\n{self.company}\n{self.location}\n{self.description}"


class JobProfile(BaseModel):
    """Structured facts pulled out of a job posting."""

    role: str = Field(description="Short normalised role name, e.g. 'backend engineer'")
    required_skills: list[str] = Field(default_factory=list)
    nice_to_have_skills: list[str] = Field(default_factory=list)
    level: Level = Level.unknown
    min_years: float | None = None
    location: str = ""
    remote: bool | None = None

    @field_validator("required_skills", "nice_to_have_skills", mode="before")
    @classmethod
    def _none_to_list(cls, v):
        return v or []

    @field_validator("level", mode="before")
    @classmethod
    def _coerce_level(cls, v):
        return coerce_level(v)


class CandidateProfile(BaseModel):
    """Structured facts pulled out of a resume (or a free-text search query)."""

    target_roles: list[str] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    level: Level = Level.unknown
    years_experience: float | None = None
    preferred_locations: list[str] = Field(default_factory=list)
    open_to_remote: bool = True
    summary: str = Field(default="", description="One-line summary of the candidate")

    @field_validator("target_roles", "skills", "preferred_locations", mode="before")
    @classmethod
    def _none_to_list(cls, v):
        return v or []

    @field_validator("level", mode="before")
    @classmethod
    def _coerce_level(cls, v):
        return coerce_level(v)

    @field_validator("open_to_remote", mode="before")
    @classmethod
    def _none_true(cls, v):
        return True if v is None else v

    def query_text(self) -> str:
        """Text used to search the job index."""
        parts = [
            " ".join(self.target_roles),
            " ".join(self.skills),
            self.level.value if self.level != Level.unknown else "",
            " ".join(self.preferred_locations),
            self.summary,
        ]
        return " ".join(p for p in parts if p).strip()


class FeatureScores(BaseModel):
    semantic: float = 0.0
    role: float = 0.0
    skills: float = 0.0
    location: float = 0.0
    experience: float = 0.0
    rerank: float | None = None


class MatchResult(BaseModel):
    job: Job
    profile: JobProfile
    score: float
    features: FeatureScores
    matched_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    explanation: str = ""


_LEVEL_ALIASES = {
    "internship": "intern", "intern": "intern", "trainee": "intern",
    "entry": "entry", "entry level": "entry", "fresher": "entry", "junior": "entry",
    "graduate": "entry", "associate": "entry", "new grad": "entry",
    "mid": "mid", "mid level": "mid", "mid-senior level": "mid", "intermediate": "mid",
    "senior": "senior", "sr": "senior", "staff": "senior",
    "lead": "lead", "principal": "lead", "director": "lead", "executive": "lead", "manager": "lead",
}


def coerce_level(v) -> Level:
    if isinstance(v, Level):
        return v
    if not v:
        return Level.unknown
    s = str(v).strip().lower().replace("_", " ")
    if s in Level.__members__:
        return Level(s)
    for key, val in _LEVEL_ALIASES.items():
        if re.search(rf"\b{re.escape(key)}\b", s):
            return Level(val)
    return Level.unknown
