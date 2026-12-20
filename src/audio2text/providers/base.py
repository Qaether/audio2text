"""STT 프로바이더 추상 인터페이스.

모든 음성 인식 엔진(로컬, 클라우드, 하이브리드)은 이 인터페이스를 구현하여
상위 파이프라인·실시간 모듈·웹 UI에서 자유롭게 교체할 수 있습니다.
"""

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
    """음성 인식(STT) 프로바이더 추상 기반 클래스."""

    @property
    @abstractmethod
    def name(self) -> str:
        """프로바이더 식별자 (예: 'local:faster-whisper', 'cloud:openai')."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """사용 중인 모델 이름."""

    @abstractmethod
    def is_available(self) -> bool:
        """현재 환경에서 이 프로바이더를 실행할 수 있는지 여부를 반환합니다."""

    @abstractmethod
    def transcribe_file(
        self,
        audio_path: str | Path,
        *,
        language: str = "auto",
        prompt: str | None = None,
    ) -> TranscriptResult:
        """오디오 파일에서 원문 텍스트와 타임스탬프 세그먼트를 추출합니다."""

    def transcribe_pcm(
        self,
        samples: np.ndarray,
        sample_rate: int = 16000,
        *,
        language: str = "auto",
        prompt: str | None = None,
    ) -> TranscriptResult:
        """메모리 상의 float32 모노 PCM 배열을 원문 텍스트로 변환합니다.

        기본 구현은 임시 WAV 파일로 저장해 `transcribe_file`에 위임합니다.
        저지연 로컬 엔진은 이 메서드를 오버라이드해 디스크 I/O 없이 처리할 수 있습니다.
        """
        validate_language_code(language, allow_auto=True)
        if samples.size == 0:
            raise ProviderExecutionError("변환할 오디오 PCM 샘플이 비어 있습니다.")

        try:
            with tempfile.TemporaryDirectory(prefix="audio2text_pcm_") as tmp_dir:
                wav_path = Path(tmp_dir) / "buffer.wav"
                AudioLoader.write_wav(samples, wav_path, sample_rate=sample_rate)
                result = self.transcribe_file(wav_path, language=language, prompt=prompt)
                result.source_path = None
                return result
        except AudioLoadError as exc:
            raise ProviderExecutionError(f"PCM 임시 WAV 변환에 실패했습니다: {exc}") from exc
        except OSError as exc:
            raise ProviderExecutionError(f"임시 파일 처리 중 오류가 발생했습니다: {exc}") from exc
