"""Thread-safe local JSON archive store for meeting transcripts and notes."""

from __future__ import annotations

import json
import logging
import re
import threading
from pathlib import Path
from typing import Any

from audio2text.config import get_default_data_dir
from audio2text.exceptions import HistoryError
from audio2text.history.models import MeetingRecord, MeetingRecordSummary

logger = logging.getLogger(__name__)
DEFAULT_HISTORY_DIR = ".audio2text_history"
_SAFE_RECORD_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _validate_record_id(record_id: str) -> str:
    cleaned = (record_id or "").strip()
    if not _SAFE_RECORD_ID_RE.match(cleaned):
        raise HistoryError(f"Invalid meeting record ID: '{record_id}'")
    return cleaned


class HistoryStore:
    """Standalone local JSON file store for saving, searching, and editing meeting history."""

    def __init__(self, storage_dir: str | Path | None = None) -> None:
        self._dir = (
            Path(storage_dir)
            if storage_dir is not None
            else get_default_data_dir() / DEFAULT_HISTORY_DIR
        )
        self._lock = threading.Lock()

    @property
    def storage_dir(self) -> Path:
        return self._dir

    def _record_path(self, record_id: str) -> Path:
        safe_id = _validate_record_id(record_id)
        return self._dir / f"{safe_id}.json"

    def _ensure_dir(self) -> None:
        try:
            self._dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise HistoryError(f"Failed to create history directory '{self._dir}': {exc}") from exc

    def _write_atomic(self, path: Path, payload: dict[str, Any]) -> None:
        tmp_path = path.with_suffix(".json.tmp")
        try:
            tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp_path.replace(path)
        except OSError as exc:
            raise HistoryError(f"Failed to write meeting history file '{path}': {exc}") from exc

    def save(self, record: MeetingRecord) -> MeetingRecord:
        """Persist a meeting record atomically."""
        with self._lock:
            self._ensure_dir()
            path = self._record_path(record.id)
            self._write_atomic(path, record.to_dict())
            return record

    def get(self, record_id: str) -> MeetingRecord:
        """Load a single meeting record by ID."""
        with self._lock:
            path = self._record_path(record_id)
            if not path.is_file():
                raise HistoryError(f"Meeting record not found: '{record_id}'")
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(raw, dict):
                    raise HistoryError(f"Corrupted meeting record format: '{record_id}'")
                return MeetingRecord.from_dict(raw)
            except HistoryError:
                raise
            except (OSError, json.JSONDecodeError) as exc:
                raise HistoryError(f"Failed to read meeting record '{record_id}': {exc}") from exc

    def list_summaries(self, *, query: str | None = None, limit: int = 100) -> list[MeetingRecordSummary]:
        """List saved meetings newest-first, optionally filtered by keyword."""
        with self._lock:
            if not self._dir.is_dir():
                return []

            needle = (query or "").strip().lower()
            records: list[MeetingRecord] = []
            for path in self._dir.glob("*.json"):
                try:
                    raw = json.loads(path.read_text(encoding="utf-8"))
                    if not isinstance(raw, dict):
                        continue
                    rec = MeetingRecord.from_dict(raw)
                except (OSError, json.JSONDecodeError, ValueError) as exc:
                    logger.warning("Skipping unreadable history file '%s': %s", path.name, exc)
                    continue

                if needle:
                    haystack_parts = [
                        rec.title,
                        rec.source_name or "",
                        " ".join(rec.speakers),
                        str(rec.transcript.get("text", "")) if isinstance(rec.transcript, dict) else "",
                        str(rec.memo.get("markdown", "")) if isinstance(rec.memo, dict) else "",
                    ]
                    if needle not in " ".join(haystack_parts).lower():
                        continue
                records.append(rec)

            records.sort(key=lambda r: r.created_at, reverse=True)
            return [r.to_summary() for r in records[: max(1, limit)]]

    def rename_speakers(self, record_id: str, mapping: dict[str, str]) -> MeetingRecord:
        """Rename speaker labels in a saved meeting and persist the updated record."""
        if not isinstance(mapping, dict) or not mapping:
            raise HistoryError("Speaker rename mapping must not be empty.")
        with self._lock:
            path = self._record_path(record_id)
            if not path.is_file():
                raise HistoryError(f"Meeting record not found: '{record_id}'")
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                record = MeetingRecord.from_dict(raw)
            except (OSError, json.JSONDecodeError) as exc:
                raise HistoryError(f"Failed to read meeting record '{record_id}': {exc}") from exc

            record.apply_speaker_rename(mapping)
            self._write_atomic(path, record.to_dict())
            return record

    def rename_title(self, record_id: str, title: str) -> MeetingRecord:
        """Rename a saved meeting's title and persist the updated record."""
        cleaned_title = (title or "").strip()
        if not cleaned_title:
            raise HistoryError("Meeting title must not be empty.")
        with self._lock:
            path = self._record_path(record_id)
            if not path.is_file():
                raise HistoryError(f"Meeting record not found: '{record_id}'")
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                record = MeetingRecord.from_dict(raw)
            except (OSError, json.JSONDecodeError) as exc:
                raise HistoryError(f"Failed to read meeting record '{record_id}': {exc}") from exc

            record.title = cleaned_title
            self._write_atomic(path, record.to_dict())
            return record

    def delete(self, record_id: str) -> None:
        """Delete a saved meeting record by ID."""
        with self._lock:
            path = self._record_path(record_id)
            if not path.is_file():
                raise HistoryError(f"Meeting record not found: '{record_id}'")
            try:
                path.unlink()
            except OSError as exc:
                raise HistoryError(f"Failed to delete meeting record '{record_id}': {exc}") from exc

    def clear_all(self) -> int:
        """Delete all saved meeting records and return the number removed."""
        with self._lock:
            if not self._dir.is_dir():
                return 0
            deleted = 0
            for path in list(self._dir.glob("*.json")):
                try:
                    path.unlink()
                    deleted += 1
                except OSError as exc:
                    raise HistoryError(f"Failed to delete meeting record '{path.name}': {exc}") from exc
            return deleted
