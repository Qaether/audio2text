"""하이브리드 STT 라우터 및 프로바이더 팩토리 모듈.

온라인(클라우드)과 오프라인(로컬) 프로바이더를 조합해 주 프로바이더가
이용 불가하거나 네트워크 오류로 실패할 경우 자동으로 폴백 프로바이더로 전환합니다.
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
    """주 프로바이더 실패 시 폴백 프로바이더로 자동 전환하는 하이브리드 STT 라우터."""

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
        logger.warning("STT 폴백 전환 (%s -> %s): %s", self._primary.name, self._fallback.name, reason)
        if self._on_fallback is not None:
            try:
                self._on_fallback(reason, error)
            except Exception:
                logger.exception("on_fallback 콜백 실행 중 오류 발생")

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
                f"주 프로바이더({self._primary.name})를 현재 사용할 수 없습니다."
            )
            self._notify_fallback(str(primary_error), primary_error)

        if not self._fallback.is_available():
            fallback_error = ProviderNotAvailableError(
                f"폴백 프로바이더({self._fallback.name})도 사용할 수 없습니다."
            )
            raise OfflineFallbackError(
                f"주 프로바이더({self._primary.name})와 폴백 프로바이더({self._fallback.name}) 모두 실행할 수 없습니다.",
                primary_error=primary_error,
                fallback_error=fallback_error,
            ) from fallback_error

        try:
            return runner(self._fallback)
        except ProviderError as exc:
            raise OfflineFallbackError(
                f"주 프로바이더({self._primary.name}) 실패 후 폴백({self._fallback.name})도 실패했습니다: {exc}",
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
    """설정에 따라 독립 STT 프로바이더(local / openai / hybrid)를 생성합니다."""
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

    raise ConfigError(f"지원하지 않는 실행 모드입니다: {config.mode}")
