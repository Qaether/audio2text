"""고수준 STT 파이프라인 파사드 모듈.

독립된 AudioLoader, STTProvider, Export 포매터를 조합하여 단일 파일 및 폴더
일괄 처리 인터페이스를 제공합니다. 각 하위 모듈은 파사드 없이도 단독 실행 가능합니다.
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
    """오디오 파일 및 PCM 버퍼에서 원문 텍스트를 추출하는 고수준 파사드."""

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
        """단일 오디오/영상 파일에서 원문 텍스트를 추출합니다."""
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
        """메모리 상의 PCM 배열을 원문 텍스트로 변환합니다."""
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
        """단일 파일 또는 디렉터리 내 모든 오디오 파일을 일괄 변환합니다."""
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
