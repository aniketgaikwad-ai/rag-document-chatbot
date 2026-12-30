"""API request/response models."""

from __future__ import annotations

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    llm_configured: bool
    llm_provider: str
    embedding_backend: str
    vector_store: str


class UploadResponse(BaseModel):
    session_id: str
    document_id: str
    filename: str
    pages: int
    chunks: int


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    session_id: str = "default"


class SourceOut(BaseModel):
    source: str
    page: int | None = None
    snippet: str
    score: float


class AskResponse(BaseModel):
    session_id: str
    answer: str
    grounded: bool
    sources: list[SourceOut]


class HistoryMessage(BaseModel):
    role: str
    content: str


class HistoryResponse(BaseModel):
    session_id: str
    messages: list[HistoryMessage]


class DocumentOut(BaseModel):
    document_id: str
    filename: str
    pages: int
    chunks: int
