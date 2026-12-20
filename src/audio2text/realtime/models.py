"""실시간 오디오 캡처 및 스트리밍 전용 데이터 모델."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from audio2text.models import TranscriptSegment

AudioChannel = Literal["me", "remote", "mixed"]


@dataclass(slots=True)
class AudioDeviceInfo:
    """탐색된 시스템 오디오 입력/루프백 장치 정보."""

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
    """실시간 캡처 장치에서 수신된 단일 PCM 오디오 프레임."""

    samples: np.ndarray
    sample_rate: int
    timestamp: float
    channel: AudioChannel = "mixed"

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError(f"샘플레이트는 양수여야 합니다: {self.sample_rate}")
        self.samples = np.asarray(self.samples, dtype=np.float32).reshape(-1)

    @property
    def duration(self) -> float:
        return float(self.samples.size) / float(self.sample_rate)


@dataclass(slots=True)
class RealtimeTranscriptEvent:
    """실시간 STT 결과 이벤트 (채널 및 타임스탬프 포함)."""

    segment: TranscriptSegment
    channel: AudioChannel
    is_final: bool = True
    provider: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment": self.segment.to_dict(),
            "channel": self.channel,
            "is_final": self.is_final,
            "provider": self.provider,
        }
