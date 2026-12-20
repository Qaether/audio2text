"""Abstract interface for speech-to-text (STT) providers."""

from __future__ import annotations

import tempfile
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from audio2text.audio.loader import AudioLoader
from audio2text.config import validate_language_code
from audio2text.exceptions import AudioLoadError, ProviderExecutionError
from audio2text.models import TranscriptResult


class STTProvider(ABC):
    """Abstract base class for pluggable STT providers."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Provider identifier (e.g., 'local:faster-whisper', 'cloud:openai')."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Active model name."""

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if this provider can run in the current environment."""

    @abstractmethod
    def transcribe_file(
        self,
        audio_path: str | Path,
        *,
        language: str = "auto",
        prompt: str | None = None,
    ) -> TranscriptResult:
        """Extract original-language transcript and timestamped segments from an audio file."""

    def transcribe_pcm(
        self,
        samples: np.ndarray,
        sample_rate: int = 16000,
        *,
        language: str = "auto",
        prompt: str | None = None,
    ) -> TranscriptResult:
        """Transcribe an in-memory float32 mono PCM array.

        Default implementation writes a temporary WAV and delegates to `transcribe_file`.
        Low-latency providers override this method to avoid disk I/O.
        """
        validate_language_code(language, allow_auto=True)
        if samples.size == 0:
            raise ProviderExecutionError("PCM audio buffer cannot be empty.")

        try:
            with tempfile.TemporaryDirectory(prefix="audio2text_pcm_") as tmp_dir:
                wav_path = Path(tmp_dir) / "buffer.wav"
                AudioLoader.write_wav(samples, wav_path, sample_rate=sample_rate)
                result = self.transcribe_file(wav_path, language=language, prompt=prompt)
                result.source_path = None
                return result
        except AudioLoadError as exc:
            raise ProviderExecutionError(f"Failed to convert PCM buffer to WAV: {exc}") from exc
        except OSError as exc:
            raise ProviderExecutionError(f"Temporary file error during PCM transcription: {exc}") from exc
