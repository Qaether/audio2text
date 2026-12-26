"""Abstract interface and JSON parsing helpers for meeting notes summarizers."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any

from audio2text.config import DEFAULT_TARGET_LANGUAGE, validate_language_code
from audio2text.exceptions import SummarizationError
from audio2text.models import TranscriptResult
from audio2text.summarizer.models import ActionItem, MeetingMemo
from audio2text.translator.models import TranslatedSegment


def format_transcript_for_summary(
    transcript: TranscriptResult,
    translated_segments: list[TranslatedSegment] | None = None,
) -> str:
    """Format a transcript (or translated segments) as a dialogue log for summarization."""
    lines: list[str] = []
    if translated_segments:
        for item in translated_segments:
            seg = item.segment
            speaker = f"[{seg.speaker}] " if seg.speaker else ""
            text = item.translated_text.strip() or seg.text.strip()
            if text:
                lines.append(f"({seg.start:06.1f}s) {speaker}{text}")
    elif transcript.segments:
        for seg in transcript.segments:
            speaker = f"[{seg.speaker}] " if seg.speaker else ""
            if seg.text.strip():
                lines.append(f"({seg.start:06.1f}s) {speaker}{seg.text.strip()}")
    elif transcript.text.strip():
        lines.append(transcript.text.strip())
    return "\n".join(lines).strip()


def parse_memo_json(
    raw_json: str,
    *,
    default_title: str,
    target_language: str,
    provider: str,
    model: str,
    duration: float,
    template: str = "standard",
) -> MeetingMemo:
    """Safely parse LLM JSON output into a MeetingMemo instance."""
    cleaned = raw_json.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()

    try:
        payload: dict[str, Any] = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise SummarizationError(f"Failed to parse meeting notes JSON response: {exc}") from exc

    if not isinstance(payload, dict):
        raise SummarizationError("Meeting notes response is not a JSON object.")

    raw_actions = payload.get("action_items", [])
    action_items: list[ActionItem] = []
    if isinstance(raw_actions, list):
        for entry in raw_actions:
            if isinstance(entry, str) and entry.strip():
                action_items.append(ActionItem(task=entry.strip()))
            elif isinstance(entry, dict) and str(entry.get("task", "")).strip():
                action_items.append(
                    ActionItem(
                        task=str(entry.get("task", "")).strip(),
                        owner=str(entry["owner"]).strip() if entry.get("owner") else None,
                        due=str(entry["due"]).strip() if entry.get("due") else None,
                    )
                )

    def _str_list(key: str) -> list[str]:
        val = payload.get(key, [])
        if not isinstance(val, list):
            return []
        return [str(item).strip() for item in val if str(item).strip()]

    return MeetingMemo(
        title=str(payload.get("title") or default_title).strip() or default_title,
        summary=str(payload.get("summary") or "").strip(),
        key_points=_str_list("key_points"),
        decisions=_str_list("decisions"),
        action_items=action_items,
        language=validate_language_code(target_language, allow_auto=False),
        provider=provider,
        model=model,
        template=(template or "standard").strip() or "standard",
        duration=duration,
    )


class SummarizerProvider(ABC):
    """Abstract base class for meeting notes summarizers."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Provider identifier."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Active model name."""

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if this provider can run in the current environment."""

    @abstractmethod
    def summarize(
        self,
        transcript: TranscriptResult,
        *,
        target_language: str = DEFAULT_TARGET_LANGUAGE,
        title: str | None = None,
        translated_segments: list[TranslatedSegment] | None = None,
        template: str = "standard",
    ) -> MeetingMemo:
        """Summarize a meeting transcript into structured MeetingMemo notes."""
