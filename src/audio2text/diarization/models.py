"""Data contracts for the standalone speaker diarization module."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class SpeakerTurn:
    """A single contiguous time span attributed to one speaker."""

    start: float
    end: float
    speaker: str
    confidence: float | None = None

    def __post_init__(self) -> None:
        if self.start < 0:
            raise ValueError(f"SpeakerTurn start must be >= 0: {self.start}")
        if self.end < self.start:
            raise ValueError(f"SpeakerTurn end ({self.end}) must be >= start ({self.start})")
        if not self.speaker or not self.speaker.strip():
            raise ValueError("SpeakerTurn speaker label must not be empty.")
        self.speaker = self.speaker.strip()

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "speaker": self.speaker,
            "confidence": round(self.confidence, 4) if self.confidence is not None else None,
        }


@dataclass
class DiarizationResult:
    """Output of a speaker diarization provider."""

    turns: list[SpeakerTurn] = field(default_factory=list)
    num_speakers: int = 0
    provider: str = ""
    model: str = ""

    def __post_init__(self) -> None:
        if self.num_speakers == 0 and self.turns:
            self.num_speakers = len({turn.speaker for turn in self.turns})

    @property
    def speakers(self) -> list[str]:
        seen: list[str] = []
        for turn in self.turns:
            if turn.speaker not in seen:
                seen.append(turn.speaker)
        return seen

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_speakers": self.num_speakers,
            "speakers": self.speakers,
            "provider": self.provider,
            "model": self.model,
            "turns": [turn.to_dict() for turn in self.turns],
        }
