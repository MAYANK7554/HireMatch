"""Stage 2: score each candidate job with signals that search alone ignores.

    score = w_semantic   * meaning match (embedding similarity, scaled within the result set)
          + w_role       * is it the kind of role the person wants / fits
          + w_skills     * skill overlap (job's skills covered + person's skills used)
          + w_location   * does the location work (city / metro / remote)
          + w_experience * does the level fit (intern, entry, mid, senior, lead)

The weights are tuned on the labelled test set (see evaluate.py), not guessed.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .geo import metro, metros
from .schemas import CandidateProfile, FeatureScores, JobProfile


@dataclass
class Weights:
    semantic: float = 0.35
    role: float = 0.20
    skills: float = 0.20
    location: float = 0.10
    experience: float = 0.15

    def as_list(self) -> list[float]:
        return [self.semantic, self.role, self.skills, self.location, self.experience]

    def normalised(self) -> "Weights":
        s = sum(self.as_list())
        if s <= 0:
            return Weights()
        return Weights(*(v / s for v in self.as_list()))

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({k: round(v, 4) for k, v in asdict(self).items()}, indent=2))

    @classmethod
    def load(cls, path: Path) -> "Weights":
        return cls(**json.loads(path.read_text()))


def skill_score(cand: CandidateProfile, job: JobProfile) -> tuple[float, list[str], list[str]]:
    have = set(cand.skills)
    req, nice = job.required_skills, job.nice_to_have_skills
    matched = [s for s in req + nice if s in have]
    missing = [s for s in req if s not in have]
    if not req and not nice:
        return 0.5, matched, missing          # job lists no skills: neutral
    if not have:
        return 0.5, matched, missing          # e.g. a short query with no skills: neutral
    got = sum(1.0 for s in req if s in have) + sum(0.5 for s in nice if s in have)
    total = len(req) + 0.5 * len(nice)
    coverage = got / total                                   # how much of the job's list they have
    precision = len(set(matched)) / len(have)                # how much of what they know the job uses
    # Both matter: coverage alone punishes short queries ("react jobs"), precision alone ignores gaps.
    return 0.5 * coverage + 0.5 * precision, matched, missing


def canonical_role(role: str) -> str:
    from .extract import guess_roles  # local import avoids a cycle

    hits = guess_roles(role, limit=1)
    return hits[0] if hits else role.strip().lower()


def role_score(cand: CandidateProfile, job: JobProfile) -> float:
    if not cand.target_roles or not job.role:
        return 0.5                             # unknown: neutral
    jr = canonical_role(job.role)
    return 1.0 if any(canonical_role(r) == jr for r in cand.target_roles) else 0.0


def location_score(cand: CandidateProfile, job: JobProfile) -> float:
    if job.remote and cand.open_to_remote:
        return 1.0
    if not job.location:
        if job.remote is False:
            return 0.5
        return 0.0 if (job.remote and not cand.open_to_remote) else 0.5
    if not cand.preferred_locations:
        return 0.7                             # we don't know where they want to work
    job_metros = metros(job.location)        # a job can list several cities
    if any(metro(c) in job_metros for c in cand.preferred_locations):
        return 1.0
    return 0.0


def experience_score(cand: CandidateProfile, job: JobProfile) -> float:
    c, j = cand.level.rank, job.level.rank
    if c is None or j is None:
        return 0.5
    diff = j - c                               # >0: job is more senior than the person
    if diff == 0:
        return 1.0
    if diff == 1:
        return 0.4                             # a stretch
    if diff == -1:
        return 0.6                             # a step down, but doable
    return 0.0


def compute_features(cand: CandidateProfile, job: JobProfile, semantic: float) -> tuple[FeatureScores, list[str], list[str]]:
    sk, matched, missing = skill_score(cand, job)
    return (
        FeatureScores(semantic=semantic, role=role_score(cand, job), skills=sk, location=location_score(cand, job),
                      experience=experience_score(cand, job)),
        matched,
        missing,
    )


def combine(f: FeatureScores, w: Weights) -> float:
    w = w.normalised()
    return (w.semantic * f.semantic + w.role * f.role + w.skills * f.skills
            + w.location * f.location + w.experience * f.experience)


def minmax(values: list[float]) -> list[float]:
    if not values:
        return []
    lo, hi = min(values), max(values)
    if hi - lo < 1e-9:
        return [0.5 for _ in values]
    return [(v - lo) / (hi - lo) for v in values]

