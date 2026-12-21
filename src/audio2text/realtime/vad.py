"""Zero-dependency RMS energy-based Voice Activity Detector (VAD)."""

from __future__ import annotations

import numpy as np

from audio2text.exceptions import AudioCaptureError


class EnergyVAD:
    """Standalone RMS energy VAD utterance segmenter."""

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        energy_threshold: float = 0.0004,
        min_speech_seconds: float = 0.35,
        silence_duration_seconds: float = 0.45,
        max_utterance_seconds: float = 6.0,
    ) -> None:
        if sample_rate <= 0:
            raise AudioCaptureError(f"sample_rate must be positive: {sample_rate}")
        if energy_threshold < 0:
            raise AudioCaptureError(f"energy_threshold must be non-negative: {energy_threshold}")
        if min_speech_seconds <= 0 or silence_duration_seconds <= 0 or max_utterance_seconds <= 0:
            raise AudioCaptureError("VAD duration thresholds must all be positive.")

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
        """Compute root-mean-square energy for a PCM array."""
        if samples.size == 0:
            return 0.0
        arr = np.asarray(samples, dtype=np.float32)
        return float(np.sqrt(np.mean(arr * arr)))

    def push(self, samples: np.ndarray) -> np.ndarray | None:
        """Push an incoming frame and emit a complete utterance when speech ends."""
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
        """Emit any buffered speech immediately and reset internal state."""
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
        """Reset buffers and VAD state."""
        self._buffer.clear()
        self._buffered_samples = 0
        self._speech_samples = 0
        self._trailing_silence_samples = 0
        self._in_speech = False
