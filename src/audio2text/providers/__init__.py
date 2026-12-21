"""OpenAI STT provider package and factory."""

from __future__ import annotations

from audio2text.config import TranscribeConfig
from audio2text.providers.base import STTProvider
from audio2text.providers.openai_api import OpenAIProvider


def create_stt_provider(config: TranscribeConfig) -> STTProvider:
    """Create the OpenAI STT provider from a TranscribeConfig."""
    return OpenAIProvider(
        api_key=config.openai_api_key,
        model=config.openai_model,
        timeout=config.openai_timeout,
        chunk_duration_seconds=config.chunk_duration_seconds,
        max_upload_bytes=config.max_upload_bytes,
    )


__all__ = ["OpenAIProvider", "STTProvider", "create_stt_provider"]
