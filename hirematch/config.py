"""Settings, read from environment variables (or a .env file)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")  # explicit path: works whatever folder the app is started from
except ImportError:  # dotenv is optional
    pass


def _float_env(name: str, default: float) -> float:
    try:
        return float(os.getenv(name) or default)
    except ValueError:
        return default


@dataclass
class Settings:
    llm_base_url: str | None = field(default_factory=lambda: os.getenv("LLM_BASE_URL"))
    llm_api_key: str | None = field(default_factory=lambda: os.getenv("LLM_API_KEY"))
    llm_model: str | None = field(default_factory=lambda: os.getenv("LLM_MODEL"))
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    )
    rerank_model: str = field(
        default_factory=lambda: os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    )
    llm_timeout: float = field(default_factory=lambda: _float_env("LLM_TIMEOUT", 30.0))
    llm_reasoning_effort: str | None = field(default_factory=lambda: os.getenv("LLM_REASONING_EFFORT") or None)
    index_dir: Path = field(default_factory=lambda: ROOT / os.getenv("INDEX_DIR", "index"))
    cache_dir: Path = field(default_factory=lambda: ROOT / os.getenv("CACHE_DIR", ".cache"))

    @property
    def llm_enabled(self) -> bool:
        return bool(self.llm_api_key and self.llm_model)


def get_settings() -> Settings:
    return Settings()
