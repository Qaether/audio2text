"""Data contracts for the standalone local meeting history module."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
import uuid

from audio2text.formatters.export import format_transcript
from audio2text.models import TranscriptResult


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _extract_speakers(transcript: dict[str, Any] | None) -> list[str]:
    if not isinstance(transcript, dict):
        return []
    seen: list[str] = []
    for seg in transcript.get("segments", []) or []:
        if isinstance(seg, dict):
            spk = seg.get("speaker")
            if isinstance(spk, str) and spk.strip() and spk.strip() not in seen:
                seen.append(spk.strip())
    return seen


@dataclass
class MeetingRecordSummary:
    """Lightweight metadata entry for listing and searching saved meetings."""

    id: str
    title: str
    created_at: str
    source_type: str  # "live" | "file"
    source_name: str | None = None
    language: str = "auto"
    target_language: str = "ko"
    duration: float = 0.0
    segment_count: int = 0
    speakers: list[str] = field(default_factory=list)
    has_memo: bool = False
    preview: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "created_at": self.created_at,
            "source_type": self.source_type,
            "source_name": self.source_name,
            "language": self.language,
            "target_language": self.target_language,
            "duration": round(self.duration, 2),
            "segment_count": self.segment_count,
            "speakers": list(self.speakers),
            "has_memo": self.has_memo,
            "preview": self.preview,
        }


@dataclass
class MeetingRecord:
    """Complete archived record of a live meeting or transcribed audio file."""

    title: str
    source_type: str = "live"  # "live" | "file"
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    created_at: str = field(default_factory=_utc_now_iso)
    source_name: str | None = None
    language: str = "auto"
    target_language: str = "ko"
    transcript: dict[str, Any] | None = None
    translations: list[dict[str, Any]] = field(default_factory=list)
    memo: dict[str, Any] | None = None
    exports: dict[str, str | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.title = (self.title or "Untitled Meeting").strip() or "Untitled Meeting"
        if self.source_type not in {"live", "file"}:
            self.source_type = "live"
        if not self.exports and isinstance(self.transcript, dict):
            self.rebuild_exports()

    @property
    def speakers(self) -> list[str]:
        return _extract_speakers(self.transcript)

    def rebuild_exports(self) -> None:
        """Regenerate TXT/SRT/VTT/JSON/Markdown exports from the current transcript and memo."""
        if isinstance(self.transcript, dict):
            tr_obj = TranscriptResult.from_dict(self.transcript)
            self.exports = {
                "txt": format_transcript(tr_obj, "txt"),
                "srt": format_transcript(tr_obj, "srt"),
                "vtt": format_transcript(tr_obj, "vtt"),
                "json": format_transcript(tr_obj, "json"),
                "markdown": self.memo.get("markdown") if isinstance(self.memo, dict) else None,
            }

    def apply_speaker_rename(self, mapping: dict[str, str]) -> int:
        """Rename speaker labels across transcript segments, translations, and exports.

        Returns the number of segments updated.
        """
        clean_map = {
            old.strip(): new.strip()
            for old, new in mapping.items()
            if isinstance(old, str) and isinstance(new, str) and old.strip() and new.strip()
        }
        if not clean_map:
            return 0

        updated_count = 0
        if isinstance(self.transcript, dict):
            for seg in self.transcript.get("segments", []) or []:
                if isinstance(seg, dict):
                    cur = seg.get("speaker")
                    if isinstance(cur, str) and cur in clean_map:
                        seg["speaker"] = clean_map[cur]
                        updated_count += 1

        for item in self.translations:
            if isinstance(item, dict):
                seg = item.get("segment")
                if isinstance(seg, dict):
                    cur = seg.get("speaker")
                    if isinstance(cur, str) and cur in clean_map:
                        seg["speaker"] = clean_map[cur]
                if isinstance(item.get("speaker"), str) and item["speaker"] in clean_map:
                    item["speaker"] = clean_map[item["speaker"]]

        if updated_count > 0:
            self.rebuild_exports()
        return updated_count

    def to_summary(self) -> MeetingRecordSummary:
        segments = (
            self.transcript.get("segments", [])
            if isinstance(self.transcript, dict)
            else []
        ) or []
        duration = (
            float(self.transcript.get("duration", 0.0) or 0.0)
            if isinstance(self.transcript, dict)
            else 0.0
        )
        raw_text = ""
        if isinstance(self.memo, dict) and self.memo.get("summary"):
            raw_text = str(self.memo["summary"])
        elif isinstance(self.transcript, dict) and self.transcript.get("text"):
            raw_text = str(self.transcript["text"])
        preview = raw_text.strip().replace("\n", " ")[:160]

        return MeetingRecordSummary(
            id=self.id,
            title=self.title,
            created_at=self.created_at,
            source_type=self.source_type,
            source_name=self.source_name,
            language=self.language,
            target_language=self.target_language,
            duration=duration,
            segment_count=len(segments),
            speakers=self.speakers,
            has_memo=bool(isinstance(self.memo, dict) and self.memo.get("markdown")),
            preview=preview,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "created_at": self.created_at,
            "source_type": self.source_type,
            "source_name": self.source_name,
            "language": self.language,
            "target_language": self.target_language,
            "speakers": self.speakers,
            "transcript": self.transcript,
            "translations": self.translations,
            "memo": self.memo,
            "exports": self.exports,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MeetingRecord:
        return cls(
            id=str(data.get("id") or uuid.uuid4().hex[:12]),
            title=str(data.get("title") or "Untitled Meeting"),
            created_at=str(data.get("created_at") or _utc_now_iso()),
            source_type=str(data.get("source_type") or "live"),
            source_name=data.get("source_name"),
            language=str(data.get("language") or "auto"),
            target_language=str(data.get("target_language") or "ko"),
            transcript=data.get("transcript"),
            translations=list(data.get("translations") or []),
            memo=data.get("memo"),
            exports=dict(data.get("exports") or {}),
        )
