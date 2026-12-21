"""Hybrid translation router and factory module."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

from audio2text.config import DEFAULT_TARGET_LANGUAGE, load_env_values
from audio2text.exceptions import (
    ConfigError,
    OfflineFallbackError,
    ProviderError,
    ProviderNotAvailableError,
    TranslationError,
)
from audio2text.translator.base import TranslationProvider
from audio2text.translator.local_translator import OllamaTranslator
from audio2text.translator.models import TranslationResult
from audio2text.translator.openai_translator import OpenAITranslator

logger = logging.getLogger(__name__)


class HybridTranslationProvider(TranslationProvider):
    """Hybrid translator that falls back to a local provider when the primary fails."""

    def __init__(
        self,
        primary: TranslationProvider,
        fallback: TranslationProvider,
        *,
        on_fallback: Callable[[str, Exception | None], None] | None = None,
    ) -> None:
        self._primary = primary
        self._fallback = fallback
        self._on_fallback = on_fallback

    @property
    def name(self) -> str:
        return f"hybrid({self._primary.name}->{self._fallback.name})"

    @property
    def model_name(self) -> str:
        return f"{self._primary.model_name}|{self._fallback.model_name}"

    def is_available(self) -> bool:
        return self._primary.is_available() or self._fallback.is_available()

    def _notify(self, reason: str, error: Exception | None) -> None:
        logger.warning("Translation fallback (%s -> %s): %s", self._primary.name, self._fallback.name, reason)
        if self._on_fallback is not None:
            try:
                self._on_fallback(reason, error)
            except Exception:
                logger.exception("Error in on_fallback callback")

    def translate_text(
        self,
        text: str,
        *,
        target_language: str = DEFAULT_TARGET_LANGUAGE,
        source_language: str = "auto",
        context: list[tuple[str, str]] | None = None,
    ) -> TranslationResult:
        primary_error: Exception | None = None

        if self._primary.is_available():
            try:
                return self._primary.translate_text(
                    text,
                    target_language=target_language,
                    source_language=source_language,
                    context=context,
                )
            except (ProviderError, TranslationError) as exc:
                primary_error = exc
                self._notify(str(exc), exc)
        else:
            primary_error = ProviderNotAvailableError(
                f"Primary translation provider ({self._primary.name}) is unavailable."
            )
            self._notify(str(primary_error), primary_error)

        if not self._fallback.is_available():
            fallback_error = ProviderNotAvailableError(
                f"Fallback translation provider ({self._fallback.name}) is also unavailable."
            )
            raise OfflineFallbackError(
                "Both online (OpenAI) and offline (Ollama) translation providers are unavailable.",
                primary_error=primary_error,
                fallback_error=fallback_error,
            ) from fallback_error

        try:
            return self._fallback.translate_text(
                text,
                target_language=target_language,
                source_language=source_language,
                context=context,
            )
        except (ProviderError, TranslationError) as exc:
            raise OfflineFallbackError(
                f"Primary and fallback ({self._fallback.name}) translation failed: {exc}",
                primary_error=primary_error,
                fallback_error=exc,
            ) from exc


def create_translator(
    *,
    mode: str = "auto",
    prefer: str = "openai",
    env_dir: str | Path | None = None,
    openai_api_key: str | None = None,
    openai_model: str | None = None,
    ollama_base_url: str | None = None,
    ollama_model: str | None = None,
    on_fallback: Callable[[str, Exception | None], None] | None = None,
) -> TranslationProvider:
    """Create a standalone or hybrid translation provider."""
    env = load_env_values(env_dir)
    api_key = openai_api_key if openai_api_key is not None else (env.get("OPENAI_API_KEY", "").strip() or None)
    oai_model = (
        openai_model
        or env.get("AUDIO2TEXT_OPENAI_TRANSLATE_MODEL", "").strip()
        or env.get("AUDIO2TEXT_OPENAI_CHAT_MODEL", "").strip()
        or "gpt-6-luna"
    )
    ol_url = ollama_base_url or env.get("AUDIO2TEXT_OLLAMA_BASE_URL", "").strip() or "http://127.0.0.1:11434"
    ol_model = ollama_model or env.get("AUDIO2TEXT_OLLAMA_MODEL", "").strip() or "qwen2.5:7b"

    cloud = OpenAITranslator(api_key=api_key, model=oai_model)
    local = OllamaTranslator(base_url=ol_url, model=ol_model)

    if mode == "openai":
        return cloud
    if mode == "local":
        return local
    if mode == "auto":
        if prefer == "local":
            return HybridTranslationProvider(local, cloud, on_fallback=on_fallback)
        return HybridTranslationProvider(cloud, local, on_fallback=on_fallback)
    raise ConfigError(f"Unsupported translation mode: '{mode}' (allowed: auto, local, openai)")
