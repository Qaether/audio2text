"""Base protocol and transcript alignment utilities for speaker diarization."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from audio2text.diarization.models import DiarizationResult, SpeakerTurn
from audio2text.models import TranscriptResult, TranscriptSegment


def _overlap_seconds(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def _canonicalize_speaker_labels(turns: list[SpeakerTurn], prefix: str = "Speaker") -> list[SpeakerTurn]:
    """Renumber speaker labels chronologically by first appearance (Speaker 1, Speaker 2, ...)."""
    ordered = sorted(turns, key=lambda t: (t.start, t.end))
    mapping: dict[str, str] = {}
    normalized: list[SpeakerTurn] = []
    for turn in ordered:
        if turn.speaker not in mapping:
            mapping[turn.speaker] = f"{prefix} {len(mapping) + 1}"
        normalized.append(
            SpeakerTurn(
                start=turn.start,
                end=turn.end,
                speaker=mapping[turn.speaker],
                confidence=turn.confidence,
            )
        )
    return normalized


def align_speakers(
    transcript: TranscriptResult,
    turns: list[SpeakerTurn],
    *,
    fallback_nearest: bool = True,
) -> TranscriptResult:
    """Assign speaker labels from diarization turns onto transcript segments.

    Returns a new ``TranscriptResult`` copy without mutating the caller's segments.
    """
    if not transcript.segments:
        return TranscriptResult(
            text=transcript.text,
            segments=[],
            language=transcript.language,
            duration=transcript.duration,
            provider=transcript.provider,
            model=transcript.model,
            source_path=transcript.source_path,
        )

    annotated_segments: list[TranscriptSegment] = []
    for seg in transcript.segments:
        assigned: str | None = seg.speaker
        if turns:
            overlap_by_speaker: dict[str, float] = {}
            for turn in turns:
                ov = _overlap_seconds(seg.start, seg.end, turn.start, turn.end)
                if ov > 0.0:
                    overlap_by_speaker[turn.speaker] = overlap_by_speaker.get(turn.speaker, 0.0) + ov

            if overlap_by_speaker:
                assigned = max(overlap_by_speaker.items(), key=lambda item: item[1])[0]
            elif fallback_nearest:
                seg_mid = 0.5 * (seg.start + seg.end)
                nearest = min(
                    turns,
                    key=lambda t: min(abs(seg_mid - t.start), abs(seg_mid - t.end)),
                )
                assigned = nearest.speaker

        annotated_segments.append(
            TranscriptSegment(
                start=seg.start,
                end=seg.end,
                text=seg.text,
                language=seg.language,
                speaker=assigned,
                confidence=seg.confidence,
            )
        )

    return TranscriptResult(
        text=transcript.text,
        segments=annotated_segments,
        language=transcript.language,
        duration=transcript.duration,
        provider=transcript.provider,
        model=transcript.model,
        source_path=transcript.source_path,
    )


class DiarizerProvider(ABC):
    """Abstract interface for standalone speaker diarization providers."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Short provider identifier (e.g. 'local:acoustic', 'local:pyannote')."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Model or algorithm identifier."""

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if this diarizer can execute in the current environment."""

    @abstractmethod
    def diarize_file(
        self,
        audio_path: str | Path,
        *,
        num_speakers: int | None = None,
        min_speakers: int = 1,
        max_speakers: int = 6,
        segments: list[TranscriptSegment] | None = None,
    ) -> DiarizationResult:
        """Identify speaker turns in an audio file."""

    def diarize_transcript(
        self,
        audio_path: str | Path,
        transcript: TranscriptResult,
        *,
        num_speakers: int | None = None,
        min_speakers: int = 1,
        max_speakers: int = 6,
    ) -> tuple[TranscriptResult, DiarizationResult]:
        """Run diarization on ``audio_path`` and return an annotated transcript copy."""
        result = self.diarize_file(
            audio_path,
            num_speakers=num_speakers,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
            segments=transcript.segments,
        )
        annotated = align_speakers(transcript, result.turns)
        return annotated, result
