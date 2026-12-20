"""Hybrid meeting notes summarizer router and factory module."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

from audio2text.config import DEFAULT_TARGET_LANGUAGE, load_env_values
from audio2text.exceptions import (
    ConfigError,
    OfflineFallbackError,
    ProviderError,
    SummarizationError,
)
from audio2text.models import TranscriptResult
from audio2text.summarizer.base import SummarizerProvider
from audio2text.summarizer.local_summarizer import ExtractiveOfflineSummarizer, OllamaSummarizer
from audio2text.summarizer.models import MeetingMemo
from audio2text.summarizer.openai_summarizer import OpenAISummarizer
from audio2text.translator.models import TranslatedSegment

logger = logging.getLogger(__name__)


class HybridSummarizerProvider(SummarizerProvider):
    """Priority-chain summarizer (e.g., OpenAI -> Ollama -> offline extractive fallback)."""

    def __init__(
        self,
        providers: list[SummarizerProvider],
        *,
        on_fallback: Callable[[str, Exception | None], None] | None = None,
    ) -> None:
        if not providers:
            raise ConfigError("At least one summarizer provider is required.")
        self._providers = providers
        self._on_fallback = on_fallback

    @property
    def name(self) -> str:
        return "hybrid(" + "->".join(p.name for p in self._providers) + ")"

    @property
    def model_name(self) -> str:
        return "|".join(p.model_name for p in self._providers)

    def is_available(self) -> bool:
        return any(p.is_available() for p in self._providers)

    def _notify_fallback(self, reason: str, exc: Exception | None) -> None:
        if self._on_fallback is not None:
            try:
                self._on_fallback(reason, exc)
            except Exception:
                logger.exception("Summarizer fallback notification callback raised an error.")

    def summarize(
        self,
        transcript: TranscriptResult,
        *,
        target_language: str = DEFAULT_TARGET_LANGUAGE,
        title: str | None = None,
        translated_segments: list[TranslatedSegment] | None = None,
    ) -> MeetingMemo:
        first_error: Exception | None = None
        last_error: Exception | None = None

        for idx, provider in enumerate(self._providers):
            if not provider.is_available():
                reason = f"Summarizer provider ({provider.name}) is unavailable."
                if idx < len(self._providers) - 1:
                    self._notify_fallback(reason, None)
                continue
            try:
                return provider.summarize(
                    transcript,
                    target_language=target_language,
                    title=title,
                    translated_segments=translated_segments,
                )
            except (ProviderError, SummarizationError) as exc:
                if first_error is None:
                    first_error = exc
                last_error = exc
                logger.warning("Summarizer (%s) failed, trying fallback: %s", provider.name, exc)
                if idx < len(self._providers) - 1:
                    self._notify_fallback(str(exc), exc)

        raise OfflineFallbackError(
            "All configured meeting notes summarizer providers failed.",
            primary_error=first_error,
            fallback_error=last_error,
        ) from last_error


def create_summarizer(
    *,
    mode: str = "auto",
    prefer: str = "openai",
    env_dir: str | Path | None = None,
    openai_api_key: str | None = None,
    openai_model: str | None = None,
    ollama_base_url: str | None = None,
    ollama_model: str | None = None,
    include_extractive_fallback: bool = True,
    on_fallback: Callable[[str, Exception | None], None] | None = None,
) -> SummarizerProvider:
    """Create a standalone or hybrid meeting notes summarizer."""
    env = load_env_values(env_dir)
    api_key = openai_api_key if openai_api_key is not None else (env.get("OPENAI_API_KEY", "").strip() or None)
    oai_model = (
        openai_model
        or env.get("AUDIO2TEXT_OPENAI_SUMMARY_MODEL", "").strip()
        or env.get("AUDIO2TEXT_OPENAI_CHAT_MODEL", "").strip()
        or "gpt-6.1-terra"
    )
    ol_url = ollama_base_url or env.get("AUDIO2TEXT_OLLAMA_BASE_URL", "").strip() or "http://127.0.0.1:11434"
    ol_model = ollama_model or env.get("AUDIO2TEXT_OLLAMA_MODEL", "").strip() or "qwen2.5:7b"

    cloud = OpenAISummarizer(api_key=api_key, model=oai_model)
    ollama = OllamaSummarizer(base_url=ol_url, model=ol_model)
    extractive = ExtractiveOfflineSummarizer()

    if mode == "openai":
        return cloud
    if mode == "local":
        chain: list[SummarizerProvider] = [ollama, extractive] if include_extractive_fallback else [ollama]
        return HybridSummarizerProvider(chain, on_fallback=on_fallback) if len(chain) > 1 else ollama
    if mode == "auto":
        chain = [ollama, cloud] if prefer == "local" else [cloud, ollama]
        if include_extractive_fallback:
            chain.append(extractive)
        return HybridSummarizerProvider(chain, on_fallback=on_fallback)

    raise ConfigError(f"Unsupported summarization mode: '{mode}' (allowed: auto, local, openai)")
