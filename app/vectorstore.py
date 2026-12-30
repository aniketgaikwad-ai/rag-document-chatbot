"""Vector stores for chunk retrieval.

``ChromaVectorStore`` is the real, persistent store (ChromaDB).
``InMemoryVectorStore`` implements the same interface with plain
cosine similarity — used by the tests and handy for a zero-install
demo (``VECTOR_STORE=memory``).

Chunks are scoped by ``session_id`` so different users'/demo sessions'
documents never leak into each other's answers.
"""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass
from typing import Protocol

from .chunking import Chunk
from .config import Settings


@dataclass
class RetrievedChunk:
    text: str
    source: str
    page: int | None
    score: float  # cosine similarity, higher is more relevant


class VectorStore(Protocol):
    def add_chunks(
        self, session_id: str, chunks: list[Chunk], embeddings: list[list[float]]
    ) -> None: ...

    def search(
        self, session_id: str, query_embedding: list[float], top_k: int
    ) -> list[RetrievedChunk]: ...

    def delete_session(self, session_id: str) -> None: ...


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


class InMemoryVectorStore:
    """Ephemeral cosine-similarity store (tests / lightweight demo)."""

    def __init__(self) -> None:
        self._rows: list[dict] = []

    def add_chunks(self, session_id, chunks, embeddings) -> None:
        for chunk, embedding in zip(chunks, embeddings):
            self._rows.append(
                {
                    "session_id": session_id,
                    "text": chunk.text,
                    "source": chunk.source,
                    "page": chunk.page,
                    "embedding": embedding,
                }
            )

    def search(self, session_id, query_embedding, top_k) -> list[RetrievedChunk]:
        scored = [
            RetrievedChunk(
                text=row["text"],
                source=row["source"],
                page=row["page"],
                score=_cosine(query_embedding, row["embedding"]),
            )
            for row in self._rows
            if row["session_id"] == session_id
        ]
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:top_k]

    def delete_session(self, session_id) -> None:
        self._rows = [r for r in self._rows if r["session_id"] != session_id]


class ChromaVectorStore:
    """Persistent ChromaDB store (cosine space)."""

    def __init__(self, persist_dir: str, collection_name: str) -> None:
        try:
            import chromadb
        except ImportError as exc:  # pragma: no cover - depends on install
            raise RuntimeError(
                "chromadb is not installed. Install requirements.txt, "
                "or set VECTOR_STORE=memory for an ephemeral demo."
            ) from exc
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=collection_name, metadata={"hnsw:space": "cosine"}
        )

    def add_chunks(self, session_id, chunks, embeddings) -> None:
        if not chunks:
            return
        self._collection.add(
            ids=[uuid.uuid4().hex for _ in chunks],
            embeddings=embeddings,
            documents=[c.text for c in chunks],
            metadatas=[
                {
                    "session_id": session_id,
                    "source": c.source,
                    "page": c.page if c.page is not None else -1,
                    "chunk_index": c.chunk_index,
                }
                for c in chunks
            ],
        )

    def search(self, session_id, query_embedding, top_k) -> list[RetrievedChunk]:
        result = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where={"session_id": session_id},
        )
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        retrieved: list[RetrievedChunk] = []
        for text, metadata, distance in zip(documents, metadatas, distances):
            page = metadata.get("page", -1)
            retrieved.append(
                RetrievedChunk(
                    text=text,
                    source=metadata.get("source", "unknown"),
                    page=page if isinstance(page, int) and page > 0 else None,
                    # Chroma cosine distance = 1 - cosine similarity.
                    score=1.0 - float(distance),
                )
            )
        return retrieved

    def delete_session(self, session_id) -> None:
        self._collection.delete(where={"session_id": session_id})


class LazyVectorStore:
    """Defers constructing the real store until first use.

    This lets the API import and answer /health even before heavy
    dependencies (chromadb) are installed; the clear install error
    then surfaces on the first upload/search instead of at startup.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._store: VectorStore | None = None

    def _load(self) -> VectorStore:
        if self._store is None:
            self._store = ChromaVectorStore(
                self._settings.chroma_persist_dir, self._settings.chroma_collection
            )
        return self._store

    def add_chunks(self, session_id, chunks, embeddings) -> None:
        self._load().add_chunks(session_id, chunks, embeddings)

    def search(self, session_id, query_embedding, top_k) -> list[RetrievedChunk]:
        return self._load().search(session_id, query_embedding, top_k)

    def delete_session(self, session_id) -> None:
        self._load().delete_session(session_id)


def build_vector_store(settings: Settings) -> VectorStore:
    if settings.vector_store == "memory":
        return InMemoryVectorStore()
    if settings.vector_store == "chroma":
        return LazyVectorStore(settings)
    raise ValueError(
        f"Unknown VECTOR_STORE '{settings.vector_store}'. Supported: chroma, memory"
    )
