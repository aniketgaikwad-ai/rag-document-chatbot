"""RAG orchestration: ingest documents, retrieve, answer with citations.

Grounding rules:
- The LLM only sees retrieved chunks and is instructed to answer
  solely from them, citing sources like ``[handbook.pdf, page 3]``.
- If retrieval finds nothing relevant (best similarity below
  ``min_similarity``), the service answers "I don't know" *without*
  calling the LLM — no hallucinated filler.
- If no LLM is configured, :class:`LLMNotConfiguredError` is raised
  with the retrieved sources attached, so the API can return a clear
  error (plus what *would* have been used) instead of a fake answer.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

from .chunking import chunk_pages
from .config import Settings
from .documents import extract_text
from .embeddings import Embedder
from .llm import ChatLLM, LLMNotConfiguredError
from .vectorstore import RetrievedChunk, VectorStore

DONT_KNOW = (
    "I don't know — I couldn't find anything relevant to that question "
    "in the uploaded documents."
)

SYSTEM_PROMPT = """You are a document question-answering assistant.
Answer the user's question using ONLY the context passages provided.
Rules:
- If the context does not contain the answer, reply exactly: "I don't know."
- Do not use outside knowledge and do not invent facts, numbers, or names.
- Cite the source of each fact inline, like [filename.pdf, page 3] or [notes.txt].
- Keep the answer concise and direct."""


@dataclass
class Source:
    source: str
    page: int | None
    snippet: str
    score: float


@dataclass
class Answer:
    answer: str
    sources: list[Source]
    grounded: bool  # False when the answer is the "I don't know" fallback


@dataclass
class IngestResult:
    document_id: str
    filename: str
    chunks: int
    pages: int


@dataclass
class _Session:
    documents: list[IngestResult] = field(default_factory=list)
    history: list[dict] = field(default_factory=list)  # {role, content}


class RagService:
    def __init__(
        self,
        settings: Settings,
        embedder: Embedder,
        vector_store: VectorStore,
        llm: ChatLLM | None,
    ) -> None:
        self.settings = settings
        self.embedder = embedder
        self.vector_store = vector_store
        self.llm = llm
        self._sessions: dict[str, _Session] = {}

    # -- sessions -----------------------------------------------------
    def _session(self, session_id: str) -> _Session:
        return self._sessions.setdefault(session_id, _Session())

    def history(self, session_id: str) -> list[dict]:
        session = self._sessions.get(session_id)
        return list(session.history) if session else []

    def documents(self, session_id: str) -> list[IngestResult]:
        session = self._sessions.get(session_id)
        return list(session.documents) if session else []

    def delete_session(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)
        self.vector_store.delete_session(session_id)

    # -- ingestion ----------------------------------------------------
    def ingest(self, session_id: str, filename: str, content: bytes) -> IngestResult:
        pages = extract_text(filename, content)
        chunks = chunk_pages(
            pages,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        embeddings = self.embedder.embed_documents([c.text for c in chunks])
        self.vector_store.add_chunks(session_id, chunks, embeddings)
        result = IngestResult(
            document_id=uuid.uuid4().hex,
            filename=filename,
            chunks=len(chunks),
            pages=len(pages),
        )
        self._session(session_id).documents.append(result)
        return result

    # -- question answering -------------------------------------------
    def ask(self, session_id: str, question: str) -> Answer:
        question = question.strip()
        if not question:
            raise ValueError("Question must not be empty.")
        session = self._session(session_id)
        session.history.append({"role": "user", "content": question})

        query_embedding = self.embedder.embed_query(question)
        retrieved = self.vector_store.search(
            session_id, query_embedding, top_k=self.settings.retrieval_top_k
        )
        relevant = [r for r in retrieved if r.score >= self.settings.min_similarity]
        sources = [self._to_source(r) for r in relevant]

        if not relevant:
            session.history.append({"role": "assistant", "content": DONT_KNOW})
            return Answer(answer=DONT_KNOW, sources=[], grounded=False)

        if self.llm is None:
            error = LLMNotConfiguredError(
                "No LLM is configured, so the question cannot be answered yet. "
                "Set LLM_PROVIDER=openai (with LLM_MODEL and LLM_API_KEY) or "
                "LLM_PROVIDER=ollama (with LLM_MODEL). See .env.example. "
                "The retrieved sources are included in this response."
            )
            error.sources = sources  # type: ignore[attr-defined]
            raise error

        prompt = self._build_prompt(question, relevant)
        answer_text = self.llm.complete(SYSTEM_PROMPT, prompt).strip()
        grounded = "i don't know" not in answer_text.lower()
        session.history.append({"role": "assistant", "content": answer_text})
        return Answer(answer=answer_text, sources=sources, grounded=grounded)

    # -- helpers --------------------------------------------------------
    @staticmethod
    def _to_source(retrieved: RetrievedChunk) -> Source:
        snippet = retrieved.text.strip().replace("\n", " ")
        if len(snippet) > 300:
            snippet = snippet[:297] + "..."
        return Source(
            source=retrieved.source,
            page=retrieved.page,
            snippet=snippet,
            score=round(retrieved.score, 4),
        )

    @staticmethod
    def _build_prompt(question: str, retrieved: list[RetrievedChunk]) -> str:
        passages = []
        for item in retrieved:
            label = item.source
            if item.page is not None:
                label += f", page {item.page}"
            passages.append(f"[{label}]\n{item.text}")
        context = "\n\n---\n\n".join(passages)
        return f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
