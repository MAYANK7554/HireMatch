"""Measure how good the ranking is, compare versions, and tune the weights.

Test set: data/eval_set.json - resumes and queries, each with graded relevant jobs
(2 = perfect match, 1 = partial match).

Metrics (higher is better, all 0..1):
  Recall@5  - share of perfect matches that appear in the top 5
  MRR@10    - 1 / rank of the first perfect match (1.0 = always first)
  nDCG@10   - quality of the whole top 10, using the 2/1/0 grades

Weight tuning: grid search over the 5 weights on HALF the test cases, then
report on the OTHER half, so the tuned score isn't just memorising the test set.
"""
from __future__ import annotations

import itertools
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .config import ROOT
from .pipeline import Matcher
from .schemas import CandidateProfile, MatchResult
from .scoring import Weights

EVAL_SET = ROOT / "data" / "eval_set.json"


def load_cases(path: Path = EVAL_SET) -> list[dict]:
    return json.loads(path.read_text())


# ---------------------------------------------------------------- metrics
def recall_at(ranked: list[str], rel: dict[str, int], k: int = 5) -> float:
    perfect = {j for j, g in rel.items() if g >= 2}
    if not perfect:
        return 0.0
    return len(perfect & set(ranked[:k])) / len(perfect)


def mrr_at(ranked: list[str], rel: dict[str, int], k: int = 10) -> float:
    for i, j in enumerate(ranked[:k]):
        if rel.get(j, 0) >= 2:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at(ranked: list[str], rel: dict[str, int], k: int = 10) -> float:
    dcg = sum((2 ** rel.get(j, 0) - 1) / math.log2(i + 2) for i, j in enumerate(ranked[:k]))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


@dataclass
class Scores:
    recall5: float
    mrr10: float
    ndcg10: float
    n: int

    def row(self, name: str) -> str:
        return f"| {name} | {self.recall5:.3f} | {self.mrr10:.3f} | {self.ndcg10:.3f} |"


def score_rankings(rankings: list[list[str]], cases: list[dict]) -> Scores:
    n = len(cases)
    return Scores(
        recall5=sum(recall_at(r, c["relevant"]) for r, c in zip(rankings, cases)) / n,
        mrr10=sum(mrr_at(r, c["relevant"]) for r, c in zip(rankings, cases)) / n,
        ndcg10=sum(ndcg_at(r, c["relevant"]) for r, c in zip(rankings, cases)) / n,
        n=n,
    )


# ---------------------------------------------------------------- running
def candidate_profiles(m: Matcher, cases: list[dict]) -> list[CandidateProfile]:
    """Extract each test resume once (LLM calls are cached anyway)."""
    return [m.profile(c["text"]) for c in cases]


def run_mode(m: Matcher, cases, profiles, mode: str, weights: Weights | None = None, rerank: bool = False) -> Scores:
    rankings = [
        [r.job.job_id for r in m.match(c["text"], profile=p, top_k=10, mode=mode, weights=weights, rerank=rerank)]
        for c, p in zip(cases, profiles)
    ]
    return score_rankings(rankings, cases)


def _candidate_pools(m: Matcher, cases, profiles, retrieve_k: int = 50) -> list[list[MatchResult]]:
    # Get the full scored pool once; re-weighting is then just arithmetic.
    return [m.match(c["text"], profile=p, top_k=retrieve_k, retrieve_k=retrieve_k, mode="full")
            for c, p in zip(cases, profiles)]


def _pool_arrays(pool: list[MatchResult]) -> tuple[np.ndarray, list[str]]:
    feats = np.array([[r.features.semantic, r.features.role, r.features.skills, r.features.location,
                       r.features.experience] for r in pool], dtype=np.float64)
    return feats, [r.job.job_id for r in pool]


def _rank_pool(pool: tuple[np.ndarray, list[str]], w: Weights) -> list[str]:
    feats, ids = pool
    if len(ids) == 0:
        return []
    wn = w.normalised()
    scores = feats @ np.array(wn.as_list())
    order = np.argsort(-scores, kind="stable")[:10]
    return [ids[i] for i in order]


def tune_weights(m: Matcher, cases, profiles, step: float = 0.05, metric: str = "ndcg10") -> tuple[Weights, Scores, Scores]:
    """Grid-search weights on even-numbered cases, report on odd-numbered cases."""
    tune_idx = list(range(0, len(cases), 2))
    test_idx = list(range(1, len(cases), 2))
    pools = [_pool_arrays(p) for p in _candidate_pools(m, cases, profiles)]
    n_steps = int(round(1 / step))
    best: tuple[float, Weights] | None = None
    for a, b, c, d in itertools.product(range(n_steps + 1), repeat=4):
        e = n_steps - a - b - c - d
        if e < 0:
            continue
        w = Weights(a * step, b * step, c * step, d * step, e * step)
        s = score_rankings([_rank_pool(pools[i], w) for i in tune_idx], [cases[i] for i in tune_idx])
        val = getattr(s, metric)
        if best is None or val > best[0] + 1e-9:
            best = (val, w)
    w = best[1]
    tune_s = score_rankings([_rank_pool(pools[i], w) for i in tune_idx], [cases[i] for i in tune_idx])
    test_s = score_rankings([_rank_pool(pools[i], w) for i in test_idx], [cases[i] for i in test_idx])
    return w, tune_s, test_s


def full_report(m: Matcher, cases: list[dict], tuned: Weights | None = None, with_rerank: bool = False) -> tuple[str, dict]:
    profiles = candidate_profiles(m, cases)
    test_idx = list(range(1, len(cases), 2))
    test_cases = [cases[i] for i in test_idx]
    test_profiles = [profiles[i] for i in test_idx]

    rows: dict[str, Scores] = {}
    rows["BM25 only (keywords)"] = run_mode(m, test_cases, test_profiles, "bm25")
    rows["Embeddings only (meaning)"] = run_mode(m, test_cases, test_profiles, "dense")
    rows["Hybrid (BM25 + embeddings, RRF)"] = run_mode(m, test_cases, test_profiles, "hybrid")
    rows["Hybrid + scoring (default weights)"] = run_mode(m, test_cases, test_profiles, "full", weights=Weights())
    if tuned is not None:
        rows["Hybrid + scoring (tuned weights)"] = run_mode(m, test_cases, test_profiles, "full", weights=tuned)
    if with_rerank and m.reranker is not None:
        rows["Hybrid + scoring + cross-encoder re-rank"] = run_mode(
            m, test_cases, test_profiles, "full", weights=tuned or Weights(), rerank=True)

    lines = [
        f"Evaluated on {len(test_cases)} held-out test cases (odd-numbered cases; weights were tuned on the even ones).",
        f"Embeddings: `{m.embedder.name}` · Extractor: `{m.extractor.name}`",
        "",
        "| System | Recall@5 | MRR@10 | nDCG@10 |",
        "|---|---|---|---|",
        *[s.row(name) for name, s in rows.items()],
    ]
    if tuned is not None:
        tw = tuned.normalised()
        lines += ["", f"Tuned weights: semantic={tw.semantic:.2f}, role={tw.role:.2f}, skills={tw.skills:.2f}, "
                      f"location={tw.location:.2f}, experience={tw.experience:.2f}"]
    data = {name: asdict(s) for name, s in rows.items()}
    return "\n".join(lines), data
