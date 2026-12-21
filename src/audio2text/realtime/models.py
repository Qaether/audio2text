"""Data models for real-time audio capture and streaming."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from audio2text.models import TranscriptSegment

AudioChannel = Literal["me", "remote", "mixed"]


@dataclass(slots=True)
class AudioDeviceInfo:
    """Discovered system audio input or loopback device."""

    id: str
    name: str
    channels: int
    sample_rate: int
    is_loopback: bool = False
    is_default: bool = False
    backend: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "channels": self.channels,
            "sample_rate": self.sample_rate,
            "is_loopback": self.is_loopback,
            "is_default": self.is_default,
            "backend": self.backend,
        }


@dataclass(slots=True)
class RealtimeAudioChunk:
    """Single PCM audio frame received from a live capture device."""

    samples: np.ndarray
    sample_rate: int
    timestamp: float
    channel: AudioChannel = "mixed"

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError(f"Sample rate must be positive: {self.sample_rate}")
        self.samples = np.asarray(self.samples, dtype=np.float32).reshape(-1)

    @property
    def duration(self) -> float:
        return float(self.samples.size) / float(self.sample_rate)


@dataclass(slots=True)
class RealtimeTranscriptEvent:
    """Real-time STT result event with channel and timestamp metadata."""

    segment: TranscriptSegment
    channel: AudioChannel
    is_final: bool = True
    provider: str = ""
    forced_split: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment": self.segment.to_dict(),
            "channel": self.channel,
            "is_final": self.is_final,
            "provider": self.provider,
            "forced_split": self.forced_split,
        }
