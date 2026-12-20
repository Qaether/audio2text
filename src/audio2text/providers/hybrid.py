"""Hybrid STT router and provider factory.

Combines primary and fallback providers so unavailable or offline primary calls
seamlessly fail over to the fallback engine.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np

from audio2text.config import TranscribeConfig
from audio2text.exceptions import (
    ConfigError,
    OfflineFallbackError,
    ProviderError,
    ProviderNotAvailableError,
)
from audio2text.models import TranscriptResult
from audio2text.providers.base import STTProvider
from audio2text.providers.local_whisper import LocalWhisperProvider
from audio2text.providers.openai_api import OpenAIProvider

logger = logging.getLogger(__name__)


class HybridSTTProvider(STTProvider):
    """Hybrid STT router that falls back automatically when the primary provider fails."""

    def __init__(
        self,
        primary: STTProvider,
        fallback: STTProvider,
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

    def _notify_fallback(self, reason: str, error: Exception | None) -> None:
        logger.warning("STT fallback (%s -> %s): %s", self._primary.name, self._fallback.name, reason)
        if self._on_fallback is not None:
            try:
                self._on_fallback(reason, error)
            except Exception:
                logger.exception("Error in on_fallback callback")

    def _execute_with_fallback(
        self,
        runner: Callable[[STTProvider], TranscriptResult],
    ) -> TranscriptResult:
        primary_error: Exception | None = None

        if self._primary.is_available():
            try:
                return runner(self._primary)
            except ProviderError as exc:
                primary_error = exc
                self._notify_fallback(str(exc), exc)
        else:
            primary_error = ProviderNotAvailableError(
                f"Primary STT provider ({self._primary.name}) is currently unavailable."
            )
            self._notify_fallback(str(primary_error), primary_error)

        if not self._fallback.is_available():
            fallback_error = ProviderNotAvailableError(
                f"Fallback STT provider ({self._fallback.name}) is also unavailable."
            )
            raise OfflineFallbackError(
                f"Both primary ({self._primary.name}) and fallback ({self._fallback.name}) STT providers are unavailable.",
                primary_error=primary_error,
                fallback_error=fallback_error,
            ) from fallback_error

        try:
            return runner(self._fallback)
        except ProviderError as exc:
            raise OfflineFallbackError(
                f"Primary ({self._primary.name}) and fallback ({self._fallback.name}) STT providers failed: {exc}",
                primary_error=primary_error,
                fallback_error=exc,
            ) from exc

    def transcribe_file(
        self,
        audio_path: str | Path,
        *,
        language: str = "auto",
        prompt: str | None = None,
    ) -> TranscriptResult:
        return self._execute_with_fallback(
            lambda provider: provider.transcribe_file(
                audio_path,
                language=language,
                prompt=prompt,
            )
        )

    def transcribe_pcm(
        self,
        samples: np.ndarray,
        sample_rate: int = 16000,
        *,
        language: str = "auto",
        prompt: str | None = None,
    ) -> TranscriptResult:
        return self._execute_with_fallback(
            lambda provider: provider.transcribe_pcm(
                samples,
                sample_rate=sample_rate,
                language=language,
                prompt=prompt,
            )
        )


def create_stt_provider(
    config: TranscribeConfig,
    *,
    on_fallback: Callable[[str, Exception | None], None] | None = None,
) -> STTProvider:
    """Create a standalone or hybrid STT provider according to configuration."""
    local_provider = LocalWhisperProvider(
        model_size=config.local_model,
        device=config.local_device,
        compute_type=config.local_compute_type,
        vad_filter=config.vad_filter,
        beam_size=config.beam_size,
    )
    openai_provider = OpenAIProvider(
        api_key=config.openai_api_key,
        model=config.openai_model,
        timeout=config.openai_timeout,
        chunk_duration_seconds=config.chunk_duration_seconds,
        max_upload_bytes=config.max_upload_bytes,
    )

    if config.mode == "local":
        return local_provider
    if config.mode == "openai":
        return openai_provider
    if config.mode == "auto":
        if config.prefer == "local":
            return HybridSTTProvider(local_provider, openai_provider, on_fallback=on_fallback)
        return HybridSTTProvider(openai_provider, local_provider, on_fallback=on_fallback)

    raise ConfigError(f"Unsupported execution mode: {config.mode}")
