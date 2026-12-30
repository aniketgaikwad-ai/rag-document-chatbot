"""LLM providers, configured entirely through environment variables.

Supported (via LangChain chat models):
- ``LLM_PROVIDER=openai`` — any OpenAI-compatible endpoint
  (OpenAI, Azure OpenAI gateways, vLLM, LM Studio, ...). Set
  ``LLM_MODEL``, ``LLM_API_KEY`` and optionally ``LLM_BASE_URL``.
- ``LLM_PROVIDER=ollama`` — a local Ollama server. Set ``LLM_MODEL``
  (e.g. ``llama3.1``) and optionally ``OLLAMA_BASE_URL``.
- ``LLM_PROVIDER=none`` (default) — no LLM. Uploads and retrieval
  still work; the ask endpoint returns a clear 503 instead of
  fabricating an answer.
"""

from __future__ import annotations

from typing import Protocol

from .config import Settings


class LLMNotConfiguredError(RuntimeError):
    """Raised when a question is asked but no LLM provider is configured."""


class ChatLLM(Protocol):
    def complete(self, system_prompt: str, user_prompt: str) -> str: ...


class LangChainChatLLM:
    """Thin wrapper around a LangChain chat model (lazy imports)."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._model = None

    def _load(self):
        if self._model is not None:
            return self._model
        settings = self._settings
        if settings.llm_provider == "openai":
            try:
                from langchain_openai import ChatOpenAI
            except ImportError as exc:  # pragma: no cover - depends on install
                raise LLMNotConfiguredError(
                    "langchain-openai is not installed; install requirements.txt."
                ) from exc
            kwargs: dict = {
                "model": settings.llm_model,
                "api_key": settings.llm_api_key,
                "temperature": settings.llm_temperature,
            }
            if settings.llm_base_url:
                kwargs["base_url"] = settings.llm_base_url
            self._model = ChatOpenAI(**kwargs)
        elif settings.llm_provider == "ollama":
            try:
                from langchain_ollama import ChatOllama
            except ImportError as exc:  # pragma: no cover - depends on install
                raise LLMNotConfiguredError(
                    "langchain-ollama is not installed; install requirements.txt."
                ) from exc
            self._model = ChatOllama(
                model=settings.llm_model,
                base_url=settings.ollama_base_url,
                temperature=settings.llm_temperature,
            )
        else:
            raise LLMNotConfiguredError(_not_configured_message())
        return self._model

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        from langchain_core.messages import HumanMessage, SystemMessage

        model = self._load()
        response = model.invoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
        )
        content = response.content
        return content if isinstance(content, str) else str(content)


def _not_configured_message() -> str:
    return (
        "No LLM is configured, so questions cannot be answered yet. "
        "Set LLM_PROVIDER=openai with LLM_MODEL and LLM_API_KEY, or "
        "LLM_PROVIDER=ollama with LLM_MODEL for a local model. "
        "See .env.example."
    )


def build_llm(settings: Settings) -> ChatLLM | None:
    """Return a chat LLM, or None when no provider is configured."""
    if not settings.llm_configured:
        return None
    return LangChainChatLLM(settings)
