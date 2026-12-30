"""Embedding providers.

Default: a local Hugging Face sentence-transformers model
(``all-MiniLM-L6-v2``) so the project runs end-to-end for retrieval
without any paid API key. The model is downloaded on first use and
cached by sentence-transformers.

Any object with ``embed_documents`` / ``embed_query`` methods (the
LangChain ``Embeddings`` interface) can be plugged in instead — the
tests use a tiny deterministic fake.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from .config import Settings


@runtime_checkable
class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class SentenceTransformerEmbedder:
    """Local embeddings via sentence-transformers (lazy-loaded)."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:  # pragma: no cover - depends on install
                raise RuntimeError(
                    "sentence-transformers is not installed. "
                    "Install requirements.txt to use local embeddings."
                ) from exc
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        model = self._load()
        vectors = model.encode(texts, normalize_embeddings=True)
        return [vector.tolist() for vector in vectors]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedding_backend == "sentence-transformers":
        return SentenceTransformerEmbedder(settings.embedding_model)
    raise ValueError(
        f"Unknown EMBEDDING_BACKEND '{settings.embedding_backend}'. "
        "Supported: sentence-transformers"
    )
