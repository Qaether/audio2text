"""Shared audio and speech-to-text (STT) data contracts.

All modules across Phases 1-4 (audio loader, chunker, STT providers, formatters,
realtime capture, translation, summarization, diarization) communicate strictly
through these data models.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class AudioInfo:
    """Metadata for a loaded audio file."""

    path: str | None
    duration: float
    sample_rate: int
    channels: int
    size_bytes: int

    def __post_init__(self) -> None:
        if self.duration < 0:
            raise ValueError(f"Audio duration cannot be negative: {self.duration}")
        if self.sample_rate <= 0:
            raise ValueError(f"Sample rate must be positive: {self.sample_rate}")
        if self.channels <= 0:
            raise ValueError(f"Channel count must be positive: {self.channels}")
        if self.size_bytes < 0:
            raise ValueError(f"File size cannot be negative: {self.size_bytes}")

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "path": self.path,
            "duration": self.duration,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "size_bytes": self.size_bytes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AudioInfo:
        """Restore an instance from a dictionary."""
        return cls(
            path=data.get("path"),
            duration=float(data["duration"]),
            sample_rate=int(data["sample_rate"]),
            channels=int(data["channels"]),
            size_bytes=int(data["size_bytes"]),
        )


@dataclass(slots=True)
class AudioChunk:
    """Metadata for a single split audio chunk."""

    index: int
    start_offset: float
    end_offset: float
    audio_path: str
    size_bytes: int

    def __post_init__(self) -> None:
        if self.index < 0:
            raise ValueError(f"Chunk index cannot be negative: {self.index}")
        if self.start_offset < 0 or self.end_offset < self.start_offset:
            raise ValueError(
                f"Invalid chunk time range: {self.start_offset} ~ {self.end_offset}"
            )
        if not self.audio_path:
            raise ValueError("Chunk audio path cannot be empty.")
        if self.size_bytes < 0:
            raise ValueError(f"Chunk size cannot be negative: {self.size_bytes}")

    @property
    def duration(self) -> float:
        """Chunk duration in seconds."""
        return self.end_offset - self.start_offset


@dataclass(slots=True)
class TranscriptSegment:
    """A single timestamped speech segment."""

    start: float
    end: float
    text: str
    language: str | None = None
    speaker: str | None = None  # Reserved for speaker diarization / mic-vs-loopback tagging
    confidence: float | None = None

    def __post_init__(self) -> None:
        if self.start < 0:
            raise ValueError(f"Start time cannot be negative: {self.start}")
        if self.end < self.start:
            raise ValueError(
                f"End time ({self.end}) cannot be earlier than start time ({self.start})."
            )
        self.text = self.text.strip()

    def shifted(self, offset_seconds: float) -> TranscriptSegment:
        """Return a copy with timestamps shifted by offset_seconds."""
        return TranscriptSegment(
            start=round(self.start + offset_seconds, 3),
            end=round(self.end + offset_seconds, 3),
            text=self.text,
            language=self.language,
            speaker=self.speaker,
            confidence=self.confidence,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a dictionary."""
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
        """Restore an instance from a dictionary."""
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
    """Complete STT transcription output."""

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
            raise ValueError(f"Duration cannot be negative: {self.duration}")
        if not self.text and self.segments:
            self.text = " ".join(seg.text for seg in self.segments if seg.text).strip()
        else:
            self.text = self.text.strip()

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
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
        """Restore an instance from a dictionary."""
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
