"""Stage 1: find ~50 candidate jobs fast.

Two searches, combined:
* BM25 (keyword search). Great at exact terms like "Kubernetes" or "Selenium".
  Tokens are skill-normalised, so "k8s" in a resume matches "Kubernetes" in a job.
* Dense search (embeddings + FAISS). Great at meaning: "server-side services"
  finds "Backend Engineer" even with no shared words.

They are merged with Reciprocal Rank Fusion (RRF): each job gets
sum(1 / (60 + rank)) over the two lists. RRF only uses ranks, so we don't have
to make BM25 scores and cosine similarities comparable.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from .skills import extract_skills_rules

_STOP = set(
    "a an and are as at be by for from has have in is it its of on or our that the this to we will with you your "
    "who what which their they them i me my am looking role roles job jobs fine".split()
)
_TOKEN = re.compile(r"[a-z0-9][a-z0-9+#./-]*")


def tokenize(text: str) -> list[str]:
    toks = [t.strip("./-") for t in _TOKEN.findall(text.lower())]
    toks = [t for t in toks if t and t not in _STOP]
    # add canonical skill names as extra tokens: "k8s" -> also "kubernetes"
    for s in extract_skills_rules(text):
        toks.append("skill:" + s)
    return toks


RRF_K = 60


@dataclass
class Candidate:
    idx: int
    rrf: float
    dense: float          # cosine similarity to the query
    bm25_rank: int | None
    dense_rank: int | None


class HybridRetriever:
    def __init__(self, doc_texts: list[str], vectors: np.ndarray):
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self.index = faiss.IndexFlatIP(self.vectors.shape[1])  # inner product == cosine on normalised vectors
        self.index.add(self.vectors)
        self.bm25 = BM25Okapi([tokenize(t) for t in doc_texts])
        self.n = len(doc_texts)

    def bm25_ranking(self, query: str, k: int) -> list[int]:
        scores = self.bm25.get_scores(tokenize(query))
        order = np.argsort(-scores)[:k]
        return [int(i) for i in order if scores[i] > 0]

    def dense_ranking(self, qvec: np.ndarray, k: int) -> tuple[list[int], np.ndarray]:
        k = min(k, self.n)
        sims, ids = self.index.search(qvec.reshape(1, -1).astype(np.float32), k)
        return [int(i) for i in ids[0] if i >= 0], sims[0]

    def search(self, query: str, qvec: np.ndarray, k: int = 50, mode: str = "hybrid",
               allowed: set[int] | None = None) -> list[Candidate]:
        """mode: 'bm25', 'dense' or 'hybrid'. `allowed` restricts results (filters)."""
        pool = self.n if allowed is not None else max(k * 4, 200)  # search wider, then cut
        bm = self.bm25_ranking(query, pool) if mode in ("bm25", "hybrid") else []
        de, _ = self.dense_ranking(qvec, pool) if mode in ("dense", "hybrid") else ([], None)
        if allowed is not None:
            bm = [i for i in bm if i in allowed]
            de = [i for i in de if i in allowed]
        bm_rank = {d: r for r, d in enumerate(bm)}
        de_rank = {d: r for r, d in enumerate(de)}
        ids = set(bm_rank) | set(de_rank)
        all_sims = self.vectors @ qvec.astype(np.float32)
        cands = []
        for i in ids:
            rrf = 0.0
            if i in bm_rank:
                rrf += 1.0 / (RRF_K + bm_rank[i] + 1)
            if i in de_rank:
                rrf += 1.0 / (RRF_K + de_rank[i] + 1)
            cands.append(Candidate(i, rrf, float(all_sims[i]), bm_rank.get(i), de_rank.get(i)))
        cands.sort(key=lambda c: -c.rrf)
        return cands[:k]
