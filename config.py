"""config.py - one place for every setting the project reads from the environment.

Nothing here is hard-coded into the pipeline or the agent: the values below are
defaults, and .env (or real environment variables) overrides them. That is the
"clean configuration" the project requirements ask for, and it means switching
from a local Ollama model to another one is a one-line change.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# — paths ————————————————————————————————————————————————
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _str(name: str, default: str) -> str:
    value = os.getenv(name)
    return value.strip() if value and value.strip() else default


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, "").strip() or default)
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, "").strip() or default)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Every knob in the project, in one object."""

    # — which provider answers and embeds: ollama | gemini —
    llm_provider: str
    gemini_api_key: str
    gemini_chat_model: str
    gemini_embed_model: str
    gemini_api_base: str

    # — overrides: ollama | gemini | lexical (embeddings), ollama | gemini | extractive (answers) —
    embed_provider: str
    chat_provider: str
    lexical_dimensions: int

    # — LLM inference (Ollama) —
    ollama_base_url: str
    chat_model: str
    embed_model: str
    temperature: float
    num_ctx: int
    num_predict: int

    # — embeddings & vector retrieval —
    chunk_size: int
    chunk_overlap: int
    top_k: int
    fetch_k: int
    mmr_lambda: float
    min_score: float
    max_context_chars: int

    # — conversation state —
    history_turns: int

    # — paths & uploads —
    docs_dir: Path
    uploads_dir: Path
    index_dir: Path
    allowed_extensions: tuple[str, ...]
    max_upload_mb: int

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            llm_provider=_str("LLM_PROVIDER", "ollama").lower(),
            gemini_api_key=_str("GEMINI_API_KEY", ""),
            gemini_chat_model=_str("GEMINI_CHAT_MODEL", "gemini-2.5-flash"),
            gemini_embed_model=_str("GEMINI_EMBED_MODEL", "text-embedding-004"),
            gemini_api_base=_str("GEMINI_API_BASE", "https://generativelanguage.googleapis.com/v1beta"),
            embed_provider=_str("EMBED_PROVIDER", "auto").lower(),
            chat_provider=_str("CHAT_PROVIDER", "auto").lower(),
            lexical_dimensions=_int("LEXICAL_DIMENSIONS", 1024),
            ollama_base_url=_str("OLLAMA_BASE_URL", "http://localhost:11434"),
            chat_model=_str("CHAT_MODEL", "qwen2.5:7b-instruct"),
            embed_model=_str("EMBED_MODEL", "nomic-embed-text"),
            temperature=_float("TEMPERATURE", 0.1),
            num_ctx=_int("NUM_CTX", 4096),
            num_predict=_int("NUM_PREDICT", 700),
            chunk_size=_int("CHUNK_SIZE", 512),
            chunk_overlap=_int("CHUNK_OVERLAP", 64),
            top_k=_int("TOP_K", 4),
            fetch_k=_int("FETCH_K", 12),
            mmr_lambda=_float("MMR_LAMBDA", 0.5),
            min_score=_float("MIN_SCORE", 0.0),
            max_context_chars=_int("MAX_CONTEXT_CHARS", 6000),
            history_turns=_int("HISTORY_TURNS", 6),
            docs_dir=BASE_DIR / _str("DOCS_DIR", "data/docs"),
            uploads_dir=BASE_DIR / _str("UPLOADS_DIR", "data/uploads"),
            index_dir=BASE_DIR / _str("INDEX_DIR", "data/index"),
            allowed_extensions=(".txt", ".md", ".markdown", ".pdf", ".html", ".htm"),
            max_upload_mb=_int("MAX_UPLOAD_MB", 10),
        )


settings = Settings.from_env()
