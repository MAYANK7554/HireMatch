"""Turn text into vectors so we can search by meaning.

Default: a sentence-transformers model (all-MiniLM-L6-v2): small, free, runs on
a laptop CPU. It is downloaded from Hugging Face on first use.

Fallback: LSA (TF-IDF + SVD). No download, captures some word co-occurrence
"meaning", but much weaker. Used automatically if sentence-transformers can't
load (e.g. offline), and in tests.
"""
from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Protocol

import numpy as np

log = logging.getLogger(__name__)


def _l2norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return x / n


class Embedder(Protocol):
    name: str
    dim: int

    def fit(self, texts: list[str]) -> None: ...

    def encode(self, texts: list[str]) -> np.ndarray: ...

    def save(self, path: Path) -> None: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # heavy import, keep lazy

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.name = f"st:{model_name}"
        # newer sentence-transformers renamed this method; the old name logs a deprecation warning
        get_dim = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
        self.dim = int(get_dim())

    def fit(self, texts: list[str]) -> None:  # pre-trained, nothing to fit
        return None

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(texts, batch_size=32, show_progress_bar=len(texts) > 200, normalize_embeddings=True)
        return np.asarray(vecs, dtype=np.float32)

    def save(self, path: Path) -> None:
        (path / "embedder.txt").write_text(self.name)


class LSAEmbedder:
    """TF-IDF + truncated SVD. Fitted on the job corpus."""

    name = "lsa"

    def __init__(self, dim: int = 128):
        self.dim = dim
        self._vec = None
        self._svd = None

    def fit(self, texts: list[str]) -> None:
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, stop_words="english")
        X = self._vec.fit_transform(texts)
        k = max(2, min(self.dim, X.shape[1] - 1, X.shape[0] - 1))
        self._svd = TruncatedSVD(n_components=k, random_state=0)
        self._svd.fit(X)
        self.dim = k

    def encode(self, texts: list[str]) -> np.ndarray:
        if self._vec is None:
            raise RuntimeError("LSAEmbedder.fit() must be called first")
        return _l2norm(self._svd.transform(self._vec.transform(texts)))

    def save(self, path: Path) -> None:
        (path / "embedder.txt").write_text(self.name)
        with open(path / "lsa.pkl", "wb") as f:
            pickle.dump({"vec": self._vec, "svd": self._svd, "dim": self.dim}, f)

    @classmethod
    def load(cls, path: Path) -> "LSAEmbedder":
        with open(path / "lsa.pkl", "rb") as f:
            d = pickle.load(f)
        e = cls(d["dim"])
        e._vec, e._svd = d["vec"], d["svd"]
        return e


def get_embedder(kind: str = "auto", model_name: str | None = None) -> Embedder:
    """kind: 'st' (sentence-transformers), 'lsa', or 'auto' (st, falling back to lsa)."""
    from .config import get_settings

    model_name = model_name or get_settings().embedding_model
    if kind == "lsa":
        return LSAEmbedder()
    try:
        return SentenceTransformerEmbedder(model_name)
    except Exception as e:  # noqa: BLE001 - ImportError, network errors, ...
        if kind == "st":
            raise
        log.warning("sentence-transformers unavailable (%s). Falling back to LSA embeddings.", e)
        return LSAEmbedder()


def load_embedder(path: Path) -> Embedder:
    name = (path / "embedder.txt").read_text().strip()
    if name == "lsa":
        return LSAEmbedder.load(path)
    if name.startswith("st:"):
        return SentenceTransformerEmbedder(name[3:])
    raise ValueError(f"Unknown embedder in index: {name}")
