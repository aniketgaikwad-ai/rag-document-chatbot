"""Shared test fixtures.

Tests never download embedding models or call an LLM: a deterministic
bag-of-words hashing embedder and a fake LLM stand in for the real
providers, while chunking, document parsing, retrieval, grounding and
the API layer run for real.
"""

from __future__ import annotations

import hashlib
import math
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402
from app.vectorstore import InMemoryVectorStore  # noqa: E402


class FakeEmbedder:
    """Deterministic bag-of-words hashing embeddings (tests only)."""

    DIM = 256

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.DIM
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            index = int(hashlib.md5(token.encode()).hexdigest(), 16) % self.DIM
            vector[index] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]


class FakeLLM:
    """Records prompts and returns a canned, cited answer."""

    def __init__(self, reply: str = "Employees get 18 days of paid annual leave [sample.txt]."):
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        return self.reply


@pytest.fixture()
def settings() -> Settings:
    return Settings(
        vector_store="memory",
        llm_provider="none",
        chunk_size=300,
        chunk_overlap=50,
        retrieval_top_k=3,
        min_similarity=0.25,
    )


@pytest.fixture()
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture()
def client(settings: Settings, fake_llm: FakeLLM):
    from fastapi.testclient import TestClient

    app = create_app(
        settings=settings,
        embedder=FakeEmbedder(),
        vector_store=InMemoryVectorStore(),
        llm=fake_llm,
        llm_injected=True,
    )
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture()
def client_no_llm(settings: Settings):
    from fastapi.testclient import TestClient

    app = create_app(
        settings=settings,
        embedder=FakeEmbedder(),
        vector_store=InMemoryVectorStore(),
        llm=None,
        llm_injected=True,
    )
    with TestClient(app) as test_client:
        yield test_client
