"""Zero-dependency RMS energy-based Voice Activity Detector (VAD)."""

from __future__ import annotations

from collections import deque

import numpy as np

from audio2text.exceptions import AudioCaptureError


class EnergyVAD:
    """Standalone RMS energy VAD utterance segmenter with optional pre-roll and overlap."""

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        energy_threshold: float = 0.0004,
        min_speech_seconds: float = 0.20,
        silence_duration_seconds: float = 0.45,
        max_utterance_seconds: float = 6.0,
        pre_roll_seconds: float = 0.0,
        overlap_seconds: float = 0.0,
    ) -> None:
        if sample_rate <= 0:
            raise AudioCaptureError(f"sample_rate must be positive: {sample_rate}")
        if energy_threshold < 0:
            raise AudioCaptureError(f"energy_threshold must be non-negative: {energy_threshold}")
        if min_speech_seconds <= 0 or silence_duration_seconds <= 0 or max_utterance_seconds <= 0:
            raise AudioCaptureError("VAD duration thresholds must all be positive.")
        if pre_roll_seconds < 0 or overlap_seconds < 0:
            raise AudioCaptureError("pre_roll_seconds and overlap_seconds must be non-negative.")

        self.sample_rate = sample_rate
        self.energy_threshold = energy_threshold
        self.min_speech_seconds = min_speech_seconds
        self.silence_duration_seconds = silence_duration_seconds
        self.max_utterance_seconds = max_utterance_seconds
        self.pre_roll_seconds = pre_roll_seconds
        self.overlap_seconds = overlap_seconds

        self._pre_roll_max_samples: int = int(sample_rate * pre_roll_seconds)
        self._overlap_max_samples: int = int(sample_rate * overlap_seconds)
        self._pre_roll: deque[np.ndarray] = deque()
        self._pre_roll_samples: int = 0

        self._buffer: list[np.ndarray] = []
        self._buffered_samples: int = 0
        self._speech_samples: int = 0
        self._trailing_silence_samples: int = 0
        self._in_speech: bool = False
        self.last_flush_was_forced: bool = False

    @staticmethod
    def compute_rms(samples: np.ndarray) -> float:
        """Compute root-mean-square energy for a PCM array."""
        if samples.size == 0:
            return 0.0
        arr = np.asarray(samples, dtype=np.float32)
        return float(np.sqrt(np.mean(arr * arr)))

    def _push_pre_roll(self, arr: np.ndarray) -> None:
        if self._pre_roll_max_samples <= 0:
            return
        self._pre_roll.append(arr)
        self._pre_roll_samples += arr.size
        while self._pre_roll and self._pre_roll_samples - self._pre_roll[0].size >= self._pre_roll_max_samples:
            removed = self._pre_roll.popleft()
            self._pre_roll_samples -= removed.size

    def push(self, samples: np.ndarray) -> np.ndarray | None:
        """Push an incoming frame and emit a complete utterance when speech ends."""
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return None

        rms = self.compute_rms(arr)
        is_speech = rms >= self.energy_threshold

        if is_speech:
            if not self._in_speech and self._pre_roll:
                # Prepend pre-roll frames so the soft onset of speech is never clipped
                for pre in self._pre_roll:
                    self._buffer.append(pre)
                    self._buffered_samples += pre.size
                self._pre_roll.clear()
                self._pre_roll_samples = 0
            self._in_speech = True
            self._buffer.append(arr)
            self._buffered_samples += arr.size
            self._speech_samples += arr.size
            self._trailing_silence_samples = 0
        elif self._in_speech:
            self._buffer.append(arr)
            self._buffered_samples += arr.size
            self._trailing_silence_samples += arr.size
        else:
            self._push_pre_roll(arr)
            return None

        buffered_sec = self._buffered_samples / float(self.sample_rate)
        silence_sec = self._trailing_silence_samples / float(self.sample_rate)

        if buffered_sec >= self.max_utterance_seconds:
            return self.flush(keep_overlap=True)
        if silence_sec >= self.silence_duration_seconds:
            return self.flush(keep_overlap=False)
        return None

    def flush(self, *, keep_overlap: bool = False) -> np.ndarray | None:
        """Emit any buffered speech immediately and reset internal state."""
        self.last_flush_was_forced = False
        if not self._buffer:
            self.reset()
            return None

        speech_sec = self._speech_samples / float(self.sample_rate)
        if speech_sec < self.min_speech_seconds:
            self.reset()
            return None

        utterance = np.concatenate(self._buffer, axis=0)
        self.reset()
        self.last_flush_was_forced = keep_overlap

        if keep_overlap and self._overlap_max_samples > 0 and utterance.size > self._overlap_max_samples:
            # Retain tail audio across forced max-utterance splits so boundary words aren't dropped
            tail = utterance[-self._overlap_max_samples :].copy()
            self._buffer.append(tail)
            self._buffered_samples = tail.size
            self._speech_samples = tail.size
            self._in_speech = True
        return utterance

    def reset(self) -> None:
        """Reset buffers and VAD state."""
        self._buffer.clear()
        self._buffered_samples = 0
        self._speech_samples = 0
        self._trailing_silence_samples = 0
        self._in_speech = False
        self._pre_roll.clear()
        self._pre_roll_samples = 0
