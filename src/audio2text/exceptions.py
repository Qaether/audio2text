"""audio2text domain exception hierarchy.

All exceptions raised by external libraries (av, faster-whisper, openai, httpx,
sounddevice, etc.) are wrapped into these domain exceptions to provide consistent
error causes across standalone modules.
"""

from __future__ import annotations


class Audio2TextError(Exception):
    """Base exception for the audio2text package."""


class ConfigError(Audio2TextError):
    """Raised on invalid configuration values, invalid language codes, or missing required settings."""


class AudioLoadError(Audio2TextError):
    """Raised when an audio file is missing, empty, unsupported, corrupted, or cannot be decoded."""


class AudioChunkError(Audio2TextError):
    """Raised when splitting long audio into chunks or writing temporary chunk files fails."""


class ProviderError(Audio2TextError):
    """Base exception for STT and AI providers."""


class ProviderNotAvailableError(ProviderError):
    """Raised when a provider cannot run (missing API key, offline network, missing optional dependency)."""


class ProviderExecutionError(ProviderError):
    """Raised on runtime inference, API call, timeout, or response parsing failures."""


class OfflineFallbackError(ProviderError):
    """Raised in hybrid mode when both primary and fallback providers fail."""

    def __init__(
        self,
        message: str,
        primary_error: Exception | None = None,
        fallback_error: Exception | None = None,
    ) -> None:
        super().__init__(message)
        self.primary_error = primary_error
        self.fallback_error = fallback_error


class ExportError(Audio2TextError):
    """Raised when formatting (TXT/SRT/VTT/JSON/MD) or writing output files fails."""


class AudioCaptureError(Audio2TextError):
    """Raised when real-time microphone or system loopback audio capture fails."""


class TranslationError(Audio2TextError):
    """Raised when translation execution or response handling fails."""


class SummarizationError(Audio2TextError):
    """Raised when meeting notes summarization fails."""


class DiarizationError(Audio2TextError):
    """Raised when speaker diarization fails."""


class HistoryError(Audio2TextError):
    """Raised when saving, loading, searching, or updating local meeting history fails."""


class WebServerError(Audio2TextError):
    """Raised when starting or running the local web server or desktop wrapper fails."""
