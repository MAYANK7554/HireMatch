"""The full matching pipeline, tied together.

    resume text
      -> [LLM] extract CandidateProfile (skills, level, locations)
      -> stage 1: hybrid retrieval (BM25 + embeddings, merged with RRF)  -> top 50
      -> stage 2: weighted scoring (meaning, skills, location, level)
      -> stage 3: optional cross-encoder re-ranking of the top 20
      -> stage 4: [LLM] grounded explanation for each result
"""
from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np

from .embeddings import Embedder, load_embedder
from .explain import explain as explain_match
from .extract import Extractor, RuleExtractor
from .geo import metro, metros
from .llm import LLMClient
from .retrieve import HybridRetriever
from .schemas import CandidateProfile, Job, JobProfile, Level, MatchResult, coerce_level
from .scoring import Weights, combine, compute_features, minmax

log = logging.getLogger(__name__)

RERANK_K = 20
RERANK_WEIGHT = 0.3
EXPLAIN_WORKERS = 4


def job_doc_text(job: Job, p: JobProfile) -> str:
    """What we index for each job. Most useful facts first (embedding models truncate long text)."""
    skills = ", ".join(p.required_skills + p.nice_to_have_skills)
    where = "remote" if p.remote else p.location
    return f"{job.title}. Role: {p.role}. Skills: {skills}. Level: {p.level.value}. Location: {where}.\n{job.description[:3000]}"


def candidate_query_text(text: str, p: CandidateProfile) -> str:
    return f"{p.query_text()}\n{text[:3000]}"


class Matcher:
    def __init__(
        self,
        jobs: list[Job],
        profiles: list[JobProfile],
        embedder: Embedder,
        vectors: np.ndarray,
        extractor: Extractor | None = None,
        weights: Weights | None = None,
        llm: LLMClient | None = None,
        reranker=None,
    ):
        self.jobs = jobs
        self.profiles = profiles
        self.embedder = embedder
        self.vectors = vectors
        self.extractor = extractor or RuleExtractor()
        self.weights = weights or Weights()
        self.llm = llm
        self.reranker = reranker
        self.docs = [job_doc_text(j, p) for j, p in zip(jobs, profiles)]
        self.retriever = HybridRetriever(self.docs, vectors)
        self._by_id = {j.job_id: i for i, j in enumerate(jobs)}

    # ------------------------------------------------------------------ build
    @classmethod
    def build(
        cls,
        jobs: list[Job],
        extractor: Extractor,
        embedder: Embedder,
        workers: int = 4,
        progress: Callable[[int, int], None] | None = None,
        **kwargs,
    ) -> "Matcher":
        profiles: list[JobProfile | None] = [None] * len(jobs)
        done = 0

        def work(i: int) -> tuple[int, JobProfile]:
            return i, extractor.job(jobs[i])

        n_workers = workers if extractor.name == "llm" else 1
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            for i, prof in pool.map(work, range(len(jobs))):
                profiles[i] = prof
                done += 1
                if progress:
                    progress(done, len(jobs))
        docs = [job_doc_text(j, p) for j, p in zip(jobs, profiles)]
        embedder.fit(docs)
        vectors = embedder.encode(docs)
        return cls(jobs, profiles, embedder, vectors, extractor=extractor, **kwargs)

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        (path / "jobs.json").write_text(json.dumps([j.model_dump(mode="json") for j in self.jobs], ensure_ascii=False))
        (path / "profiles.json").write_text(json.dumps([p.model_dump(mode="json") for p in self.profiles]))
        np.save(path / "vectors.npy", self.vectors)
        self.embedder.save(path)
        (path / "meta.json").write_text(json.dumps({"n_jobs": len(self.jobs), "extractor": self.extractor.name,
                                                     "embedder": self.embedder.name}))

    @classmethod
    def load(cls, path: Path, extractor: Extractor | None = None, **kwargs) -> "Matcher":
        if not (path / "jobs.json").exists():
            raise FileNotFoundError(f"No index at {path}. Run: python -m hirematch build")
        jobs = [Job.model_validate(d) for d in json.loads((path / "jobs.json").read_text())]
        profiles = [JobProfile.model_validate(d) for d in json.loads((path / "profiles.json").read_text())]
        vectors = np.load(path / "vectors.npy")
        embedder = load_embedder(path)
        if "weights" not in kwargs and (path / "weights.json").exists():
            kwargs["weights"] = Weights.load(path / "weights.json")
        return cls(jobs, profiles, embedder, vectors, extractor=extractor, **kwargs)

    # ------------------------------------------------------------------ helpers
    def get_job(self, job_id: str) -> tuple[Job, JobProfile] | None:
        i = self._by_id.get(job_id)
        return None if i is None else (self.jobs[i], self.profiles[i])

    def profile(self, text: str) -> CandidateProfile:
        return self.extractor.candidate(text)

    def _allowed(self, location: str | None, remote_only: bool, level: str | None) -> set[int] | None:
        if not (location or remote_only or level):
            return None
        want_level = coerce_level(level) if level else None
        want_metro = metro(location) if location else None
        out = set()
        for i, p in enumerate(self.profiles):
            if remote_only and not p.remote:
                continue
            if want_metro and not (p.remote or (p.location and want_metro in metros(p.location))):
                continue
            if want_level and want_level != Level.unknown and p.level not in (want_level, Level.unknown):
                continue
            out.add(i)
        return out

    # ------------------------------------------------------------------ main API
    def match(
        self,
        text: str = "",
        profile: CandidateProfile | None = None,
        top_k: int = 10,
        mode: str = "full",
        rerank: bool = False,
        explain: bool = False,
        weights: Weights | None = None,
        retrieve_k: int = 50,
        location: str | None = None,
        remote_only: bool = False,
        level: str | None = None,
    ) -> list[MatchResult]:
        """mode: 'bm25' | 'dense' | 'hybrid' (retrieval order only) | 'full' (hybrid + scoring)."""
        profile = profile or self.profile(text)
        q = candidate_query_text(text, profile)
        qvec = self.embedder.encode([q])[0]
        allowed = self._allowed(location, remote_only, level)
        retr_mode = mode if mode in ("bm25", "dense") else "hybrid"
        cands = self.retriever.search(q, qvec, k=retrieve_k, mode=retr_mode, allowed=allowed)
        if not cands:
            return []

        sem = minmax([c.dense for c in cands])
        w = weights or self.weights
        results: list[MatchResult] = []
        for c, s in zip(cands, sem):
            jp = self.profiles[c.idx]
            feats, matched, missing = compute_features(profile, jp, s)
            score = combine(feats, w) if mode == "full" else c.rrf
            results.append(MatchResult(job=self.jobs[c.idx], profile=jp, score=score, features=feats,
                                       matched_skills=matched, missing_skills=missing))
        if mode == "full":
            results.sort(key=lambda r: -r.score)  # retrieval modes keep their own order

        if rerank and self.reranker is not None and mode == "full":
            head = results[:RERANK_K]
            rs = self.reranker.scores(q, [job_doc_text(r.job, r.profile) for r in head])
            for r, s in zip(head, rs):
                r.features.rerank = s
                r.score = (1 - RERANK_WEIGHT) * r.score + RERANK_WEIGHT * s
            head.sort(key=lambda r: -r.score)
            results = head + results[RERANK_K:]

        results = results[:top_k]
        if explain and results:
            # One LLM call per result: run a few at once instead of one after another.
            workers = min(EXPLAIN_WORKERS, len(results)) if self.llm is not None else 1
            with ThreadPoolExecutor(max_workers=workers) as pool:
                texts = list(pool.map(lambda r: explain_match(profile, r, self.llm), results))
            for r, t in zip(results, texts):
                r.explanation = t
        return results

    def search(self, query: str, top_k: int = 5, location: str | None = None,
               remote_only: bool = False, level: str | None = None) -> list[MatchResult]:
        """Free-text job search (used by the agent's search tool)."""
        return self.match(text=query, top_k=top_k, location=location, remote_only=remote_only, level=level)
