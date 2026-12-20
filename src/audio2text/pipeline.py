"""High-level STT pipeline facade.

Composes standalone AudioLoader, STTProvider, and Export formatters for single-file,
PCM buffer, and batch directory transcription.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from audio2text.audio.loader import discover_audio_files
from audio2text.config import TranscribeConfig, validate_language_code
from audio2text.formatters.export import export_transcript
from audio2text.models import TranscriptResult
from audio2text.providers.base import STTProvider
from audio2text.providers.hybrid import create_stt_provider


class Transcriber:
    """High-level facade for extracting original-language text from audio."""

    def __init__(
        self,
        config: TranscribeConfig | None = None,
        *,
        provider: STTProvider | None = None,
        on_fallback: Callable[[str, Exception | None], None] | None = None,
    ) -> None:
        self.config = config or TranscribeConfig.from_env()
        self.provider: STTProvider = provider or create_stt_provider(
            self.config,
            on_fallback=on_fallback,
        )

    def transcribe(
        self,
        audio_path: str | Path,
        *,
        language: str | None = None,
        prompt: str | None = None,
    ) -> TranscriptResult:
        """Transcribe a single audio or video file."""
        effective_lang = (
            validate_language_code(language, allow_auto=True)
            if language is not None
            else self.config.language
        )
        effective_prompt = prompt if prompt is not None else self.config.prompt
        return self.provider.transcribe_file(
            audio_path,
            language=effective_lang,
            prompt=effective_prompt,
        )

    def transcribe_pcm(
        self,
        samples: np.ndarray,
        sample_rate: int = 16000,
        *,
        language: str | None = None,
        prompt: str | None = None,
    ) -> TranscriptResult:
        """Transcribe an in-memory float32 mono PCM array."""
        effective_lang = (
            validate_language_code(language, allow_auto=True)
            if language is not None
            else self.config.language
        )
        effective_prompt = prompt if prompt is not None else self.config.prompt
        return self.provider.transcribe_pcm(
            samples,
            sample_rate=sample_rate,
            language=effective_lang,
            prompt=effective_prompt,
        )

    def transcribe_batch(
        self,
        target: str | Path,
        *,
        recursive: bool = False,
        language: str | None = None,
        output_dir: str | Path | None = None,
        formats: tuple[str, ...] | list[str] = ("txt",),
        on_progress: Callable[[Path, int, int], None] | None = None,
    ) -> list[TranscriptResult]:
        """Batch-transcribe a file or directory of audio files."""
        files = discover_audio_files(target, recursive=recursive)
        results: list[TranscriptResult] = []
        total = len(files)

        for index, file_path in enumerate(files, start=1):
            if on_progress is not None:
                on_progress(file_path, index, total)
            result = self.transcribe(file_path, language=language)
            if output_dir is not None:
                export_transcript(
                    result,
                    output_dir=output_dir,
                    stem=file_path.stem,
                    formats=formats,
                )
            results.append(result)
        return results
