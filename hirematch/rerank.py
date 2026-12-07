"""Stage 3 (optional): re-rank the top results with a cross-encoder.

Embeddings compare a resume and a job *separately* (each becomes one vector).
A cross-encoder reads the resume and the job *together* and outputs one
relevance score, which is more accurate but much slower, so we only run it on
the top ~20 results from stage 2.
"""
from __future__ import annotations

import logging
import math

log = logging.getLogger(__name__)


class CrossEncoderReranker:
    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder  # heavy import, keep lazy

        self.model_name = model_name
        self.model = CrossEncoder(model_name, max_length=512)

    def scores(self, query: str, docs: list[str]) -> list[float]:
        raw = self.model.predict([(query[:2000], d[:2000]) for d in docs])
        return [1.0 / (1.0 + math.exp(-float(s))) for s in raw]  # logits -> 0..1


def get_reranker(model_name: str | None = None) -> CrossEncoderReranker | None:
    from .config import get_settings

    model_name = model_name or get_settings().rerank_model
    try:
        return CrossEncoderReranker(model_name)
    except Exception as e:  # noqa: BLE001
        log.warning("Re-ranker unavailable (%s); continuing without it.", e)
        return None
