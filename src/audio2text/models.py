"""모듈 간 공유되는 오디오 및 음성 인식(STT) 공통 데이터 계약.

모든 Phase의 모듈(오디오 로더, 청커, STT 프로바이더, 포매터, 번역, 요약, 화자 분리)은
이 데이터 모델을 통해 느슨하게 결합됩니다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class AudioInfo:
    """로드된 오디오 파일의 메타데이터."""

    path: str | None
    duration: float
    sample_rate: int
    channels: int
    size_bytes: int

    def __post_init__(self) -> None:
        if self.duration < 0:
            raise ValueError(f"오디오 길이는 음수일 수 없습니다: {self.duration}")
        if self.sample_rate <= 0:
            raise ValueError(f"샘플레이트는 양수여야 합니다: {self.sample_rate}")
        if self.channels <= 0:
            raise ValueError(f"채널 수는 양수여야 합니다: {self.channels}")
        if self.size_bytes < 0:
            raise ValueError(f"파일 크기는 음수일 수 없습니다: {self.size_bytes}")

    def to_dict(self) -> dict[str, Any]:
        """딕셔너리로 직렬화합니다."""
        return {
            "path": self.path,
            "duration": self.duration,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "size_bytes": self.size_bytes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AudioInfo:
        """딕셔너리에서 인스턴스를 복원합니다."""
        return cls(
            path=data.get("path"),
            duration=float(data["duration"]),
            sample_rate=int(data["sample_rate"]),
            channels=int(data["channels"]),
            size_bytes=int(data["size_bytes"]),
        )


@dataclass(slots=True)
class AudioChunk:
    """분할된 단일 오디오 청크 메타데이터."""

    index: int
    start_offset: float
    end_offset: float
    audio_path: str
    size_bytes: int

    def __post_init__(self) -> None:
        if self.index < 0:
            raise ValueError(f"청크 인덱스는 음수일 수 없습니다: {self.index}")
        if self.start_offset < 0 or self.end_offset < self.start_offset:
            raise ValueError(
                f"청크 시각 범위가 올바르지 않습니다: {self.start_offset} ~ {self.end_offset}"
            )
        if not self.audio_path:
            raise ValueError("청크 오디오 경로는 비어 있을 수 없습니다.")
        if self.size_bytes < 0:
            raise ValueError(f"청크 크기는 음수일 수 없습니다: {self.size_bytes}")

    @property
    def duration(self) -> float:
        """청크의 재생 길이(초)."""
        return self.end_offset - self.start_offset


@dataclass(slots=True)
class TranscriptSegment:
    """타임스탬프가 포함된 단일 발화 세그먼트."""

    start: float
    end: float
    text: str
    language: str | None = None
    speaker: str | None = None  # 향후 화자 분리 / 마이크·스피커 분리용 예약 필드
    confidence: float | None = None

    def __post_init__(self) -> None:
        if self.start < 0:
            raise ValueError(f"시작 시각은 음수일 수 없습니다: {self.start}")
        if self.end < self.start:
            raise ValueError(
                f"종료 시각({self.end})은 시작 시각({self.start})보다 작을 수 없습니다."
            )
        self.text = self.text.strip()

    def shifted(self, offset_seconds: float) -> TranscriptSegment:
        """타임스탬프에 오프셋(초)을 더한 새 세그먼트를 반환합니다."""
        return TranscriptSegment(
            start=round(self.start + offset_seconds, 3),
            end=round(self.end + offset_seconds, 3),
            text=self.text,
            language=self.language,
            speaker=self.speaker,
            confidence=self.confidence,
        )

    def to_dict(self) -> dict[str, Any]:
        """딕셔너리로 직렬화합니다."""
        return {
            "start": self.start,
            "end": self.end,
            "text": self.text,
            "language": self.language,
            "speaker": self.speaker,
            "confidence": self.confidence,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TranscriptSegment:
        """딕셔너리에서 인스턴스를 복원합니다."""
        confidence_raw = data.get("confidence")
        return cls(
            start=float(data["start"]),
            end=float(data["end"]),
            text=str(data["text"]),
            language=data.get("language"),
            speaker=data.get("speaker"),
            confidence=float(confidence_raw) if confidence_raw is not None else None,
        )


@dataclass(slots=True)
class TranscriptResult:
    """STT 원문 추출 전체 결과."""

    text: str
    segments: list[TranscriptSegment] = field(default_factory=list)
    language: str = "unknown"
    duration: float = 0.0
    provider: str = ""
    model: str = ""
    language_probability: float | None = None
    source_path: str | None = None

    def __post_init__(self) -> None:
        if self.duration < 0:
            raise ValueError(f"전체 길이는 음수일 수 없습니다: {self.duration}")
        if not self.text and self.segments:
            self.text = " ".join(seg.text for seg in self.segments if seg.text).strip()
        else:
            self.text = self.text.strip()

    def to_dict(self) -> dict[str, Any]:
        """JSON 직렬화 가능한 딕셔너리로 변환합니다."""
        return {
            "text": self.text,
            "segments": [segment.to_dict() for segment in self.segments],
            "language": self.language,
            "language_probability": self.language_probability,
            "duration": self.duration,
            "provider": self.provider,
            "model": self.model,
            "source_path": self.source_path,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TranscriptResult:
        """딕셔너리에서 인스턴스를 복원합니다."""
        prob_raw = data.get("language_probability")
        segments = [
            TranscriptSegment.from_dict(item)
            for item in data.get("segments", [])
        ]
        return cls(
            text=str(data.get("text", "")),
            segments=segments,
            language=str(data.get("language", "unknown")),
            duration=float(data.get("duration", 0.0)),
            provider=str(data.get("provider", "")),
            model=str(data.get("model", "")),
            language_probability=float(prob_raw) if prob_raw is not None else None,
            source_path=data.get("source_path"),
        )
