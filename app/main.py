"""FastAPI application: upload documents, ask grounded questions.

Run locally:
    uvicorn app.main:app --reload --port 8000

Interactive API docs are then at http://localhost:8000/docs
"""

from __future__ import annotations

import uuid

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from .config import Settings
from .documents import DocumentParseError, UnsupportedDocumentError
from .embeddings import Embedder, build_embedder
from .llm import ChatLLM, LLMNotConfiguredError, build_llm
from .rag import RagService
from .schemas import (
    AskRequest,
    AskResponse,
    DocumentOut,
    HealthResponse,
    HistoryResponse,
    SourceOut,
    UploadResponse,
)
from .vectorstore import VectorStore, build_vector_store


def create_app(
    settings: Settings | None = None,
    embedder: Embedder | None = None,
    vector_store: VectorStore | None = None,
    llm: ChatLLM | None = None,
    llm_injected: bool = False,
) -> FastAPI:
    """App factory — dependencies are injectable for tests."""
    if settings is None:
        try:
            from dotenv import load_dotenv

            load_dotenv()
        except ImportError:
            pass
        settings = Settings.from_env()
    service = RagService(
        settings=settings,
        embedder=embedder or build_embedder(settings),
        vector_store=vector_store or build_vector_store(settings),
        llm=llm if llm_injected else build_llm(settings),
    )

    app = FastAPI(
        title="RAG Document Chatbot",
        description=(
            "Chat with your PDFs and docs. Answers are grounded in the "
            "uploaded documents and returned with cited sources."
        ),
        version="0.1.0",
    )
    app.state.service = service
    app.state.settings = settings

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            llm_configured=settings.llm_configured,
            llm_provider=settings.llm_provider,
            embedding_backend=settings.embedding_backend,
            vector_store=settings.vector_store,
        )

    @app.post("/documents/upload", response_model=UploadResponse)
    async def upload_document(
        file: UploadFile = File(...),
        session_id: str = Form("default"),
    ) -> UploadResponse:
        content = await file.read()
        max_bytes = settings.max_upload_mb * 1024 * 1024
        if len(content) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File too large. Limit is {settings.max_upload_mb} MB.",
            )
        try:
            result = service.ingest(session_id, file.filename or "upload", content)
        except UnsupportedDocumentError as exc:
            raise HTTPException(status_code=415, detail=str(exc)) from exc
        except DocumentParseError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return UploadResponse(
            session_id=session_id,
            document_id=result.document_id,
            filename=result.filename,
            pages=result.pages,
            chunks=result.chunks,
        )

    @app.get("/documents", response_model=list[DocumentOut])
    def list_documents(session_id: str = "default") -> list[DocumentOut]:
        return [
            DocumentOut(
                document_id=d.document_id,
                filename=d.filename,
                pages=d.pages,
                chunks=d.chunks,
            )
            for d in service.documents(session_id)
        ]

    @app.post("/ask", response_model=AskResponse)
    def ask(request: AskRequest):
        try:
            result = service.ask(request.session_id, request.question)
        except LLMNotConfiguredError as exc:
            sources = getattr(exc, "sources", [])
            return JSONResponse(
                status_code=503,
                content={
                    "detail": str(exc),
                    "session_id": request.session_id,
                    "sources": [
                        SourceOut(
                            source=s.source, page=s.page, snippet=s.snippet, score=s.score
                        ).model_dump()
                        for s in sources
                    ],
                },
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return AskResponse(
            session_id=request.session_id,
            answer=result.answer,
            grounded=result.grounded,
            sources=[
                SourceOut(source=s.source, page=s.page, snippet=s.snippet, score=s.score)
                for s in result.sources
            ],
        )

    @app.get("/sessions/{session_id}/history", response_model=HistoryResponse)
    def session_history(session_id: str) -> HistoryResponse:
        return HistoryResponse(
            session_id=session_id, messages=service.history(session_id)
        )

    @app.delete("/sessions/{session_id}")
    def delete_session(session_id: str) -> dict:
        service.delete_session(session_id)
        return {"session_id": session_id, "deleted": True}

    @app.post("/sessions")
    def new_session() -> dict:
        return {"session_id": uuid.uuid4().hex}

    return app


app = create_app()
