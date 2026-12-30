"""Application settings, loaded from environment variables.

No secrets live in code. Copy ``.env.example`` to ``.env`` and fill in
only what you need: the app runs (upload + retrieval) without any LLM
key, but answering questions requires an LLM provider to be configured.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    # Embeddings: "sentence-transformers" (local Hugging Face model, no key)
    embedding_backend: str = "sentence-transformers"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Vector store: "chroma" (persistent) or "memory" (ephemeral, for tests/demos)
    vector_store: str = "chroma"
    chroma_persist_dir: str = "./chroma_data"
    chroma_collection: str = "documents"

    # LLM: "none" | "openai" (any OpenAI-compatible endpoint) | "ollama"
    llm_provider: str = "none"
    llm_model: str = ""
    llm_api_key: str = ""
    llm_base_url: str = ""  # e.g. https://api.openai.com/v1 or a local gateway
    ollama_base_url: str = "http://localhost:11434"
    llm_temperature: float = 0.0

    # Chunking / retrieval
    chunk_size: int = 1000
    chunk_overlap: int = 150
    retrieval_top_k: int = 4
    # Cosine similarity below this is treated as "not in the documents".
    min_similarity: float = 0.25

    max_upload_mb: int = 20

    @property
    def llm_configured(self) -> bool:
        if self.llm_provider == "openai":
            return bool(self.llm_model and self.llm_api_key)
        if self.llm_provider == "ollama":
            return bool(self.llm_model)
        return False

    @classmethod
    def from_env(cls) -> "Settings":
        def _int(name: str, default: int) -> int:
            try:
                return int(os.getenv(name, "") or default)
            except ValueError:
                return default

        def _float(name: str, default: float) -> float:
            try:
                return float(os.getenv(name, "") or default)
            except ValueError:
                return default

        return cls(
            embedding_backend=os.getenv("EMBEDDING_BACKEND", "sentence-transformers"),
            embedding_model=os.getenv(
                "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
            ),
            vector_store=os.getenv("VECTOR_STORE", "chroma"),
            chroma_persist_dir=os.getenv("CHROMA_PERSIST_DIR", "./chroma_data"),
            chroma_collection=os.getenv("CHROMA_COLLECTION", "documents"),
            llm_provider=os.getenv("LLM_PROVIDER", "none").strip().lower(),
            llm_model=os.getenv("LLM_MODEL", ""),
            llm_api_key=os.getenv("LLM_API_KEY", ""),
            llm_base_url=os.getenv("LLM_BASE_URL", ""),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            llm_temperature=_float("LLM_TEMPERATURE", 0.0),
            chunk_size=_int("CHUNK_SIZE", 1000),
            chunk_overlap=_int("CHUNK_OVERLAP", 150),
            retrieval_top_k=_int("RETRIEVAL_TOP_K", 4),
            min_similarity=_float("MIN_SIMILARITY", 0.25),
            max_upload_mb=_int("MAX_UPLOAD_MB", 20),
        )
