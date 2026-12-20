"""외부 의존성 없는 에너지(RMS) 기반 실시간 음성 구간 검출(VAD) 모듈.

실시간 오디오 스트림을 입력받아 발화 구간만 누적하고, 무음이 일정 시간 지속되거나
최대 발화 길이에 도달하면 완성된 발화 PCM 배열을 방출합니다.
"""

from __future__ import annotations

import numpy as np

from audio2text.exceptions import AudioCaptureError


class EnergyVAD:
    """독립 사용 가능한 RMS 에너지 기반 VAD 분할기."""

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        energy_threshold: float = 0.015,
        min_speech_seconds: float = 0.25,
        silence_duration_seconds: float = 0.45,
        max_utterance_seconds: float = 6.0,
    ) -> None:
        if sample_rate <= 0:
            raise AudioCaptureError(f"sample_rate는 양수여야 합니다: {sample_rate}")
        if energy_threshold < 0:
            raise AudioCaptureError(f"energy_threshold는 0 이상이어야 합니다: {energy_threshold}")
        if min_speech_seconds <= 0 or silence_duration_seconds <= 0 or max_utterance_seconds <= 0:
            raise AudioCaptureError("VAD 시간 설정값은 모두 양수여야 합니다.")

        self.sample_rate = sample_rate
        self.energy_threshold = energy_threshold
        self.min_speech_seconds = min_speech_seconds
        self.silence_duration_seconds = silence_duration_seconds
        self.max_utterance_seconds = max_utterance_seconds

        self._buffer: list[np.ndarray] = []
        self._buffered_samples: int = 0
        self._speech_samples: int = 0
        self._trailing_silence_samples: int = 0
        self._in_speech: bool = False

    @staticmethod
    def compute_rms(samples: np.ndarray) -> float:
        """PCM 배열의 RMS 에너지를 계산합니다."""
        if samples.size == 0:
            return 0.0
        arr = np.asarray(samples, dtype=np.float32)
        return float(np.sqrt(np.mean(arr * arr)))

    def push(self, samples: np.ndarray) -> np.ndarray | None:
        """오디오 프레임을 입력하고 발화가 종료되면 누적된 발화 PCM을 반환합니다."""
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return None

        rms = self.compute_rms(arr)
        is_speech = rms >= self.energy_threshold

        if is_speech:
            self._in_speech = True
            self._buffer.append(arr)
            self._buffered_samples += arr.size
            self._speech_samples += arr.size
            self._trailing_silence_samples = 0
        elif self._in_speech:
            self._buffer.append(arr)
            self._buffered_samples += arr.size
            self._trailing_silence_samples += arr.size

        if not self._in_speech:
            return None

        buffered_sec = self._buffered_samples / float(self.sample_rate)
        silence_sec = self._trailing_silence_samples / float(self.sample_rate)

        if buffered_sec >= self.max_utterance_seconds or silence_sec >= self.silence_duration_seconds:
            return self.flush()
        return None

    def flush(self) -> np.ndarray | None:
        """버퍼에 남아 있는 발화를 즉시 방출하고 내부 상태를 초기화합니다."""
        if not self._buffer:
            self.reset()
            return None

        speech_sec = self._speech_samples / float(self.sample_rate)
        if speech_sec < self.min_speech_seconds:
            self.reset()
            return None

        utterance = np.concatenate(self._buffer, axis=0)
        self.reset()
        return utterance

    def reset(self) -> None:
        """내부 버퍼와 상태를 초기화합니다."""
        self._buffer.clear()
        self._buffered_samples = 0
        self._speech_samples = 0
        self._trailing_silence_samples = 0
        self._in_speech = False
