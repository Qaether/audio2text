"""Offline local meeting notes providers (Ollama LLM + deterministic extractive fallback)."""

from __future__ import annotations

from typing import Any

import httpx

from audio2text.config import DEFAULT_TARGET_LANGUAGE, validate_language_code
from audio2text.exceptions import ProviderNotAvailableError, SummarizationError
from audio2text.models import TranscriptResult
from audio2text.summarizer.base import (
    SummarizerProvider,
    format_transcript_for_summary,
    parse_memo_json,
)
from audio2text.summarizer.models import ActionItem, MeetingMemo
from audio2text.translator.models import TranslatedSegment

_DECISION_CUES: tuple[str, ...] = (
    "decided",
    "agreed",
    "confirm",
    "approved",
    "concluded",
    "결정",
    "합의",
    "확정",
    "결론",
    "決定",
    "合意",
    "决定",
    "décidé",
    "acordado",
    "entschieden",
)

_ACTION_CUES: tuple[str, ...] = (
    "todo",
    "action",
    "follow up",
    "i will ",
    "we will ",
    "will prepare",
    "will send",
    "will share",
    "will finish",
    "will review",
    "need to",
    "prepare",
    "send",
    "할 일",
    "진행",
    "준비",
    "공유",
    "작성",
    "担当",
    "対応",
    "负责",
)


class OllamaSummarizer(SummarizerProvider):
    """Offline meeting notes generator powered by a local Ollama server."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "qwen2.5:7b",
        timeout: float = 90.0,
        http_client: Any | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._timeout = timeout
        self._http_client = http_client

    @property
    def name(self) -> str:
        return "local:ollama"

    @property
    def model_name(self) -> str:
        return self._model

    def is_available(self) -> bool:
        if self._http_client is not None:
            return True
        try:
            with httpx.Client(timeout=1.5) as client:
                resp = client.get(f"{self._base_url}/api/tags")
                return resp.status_code == 200
        except Exception:
            return False

    def summarize(
        self,
        transcript: TranscriptResult,
        *,
        target_language: str = DEFAULT_TARGET_LANGUAGE,
        title: str | None = None,
        translated_segments: list[TranslatedSegment] | None = None,
    ) -> MeetingMemo:
        target = validate_language_code(target_language, allow_auto=False)
        dialogue = format_transcript_for_summary(transcript, translated_segments)
        default_title = title or "Meeting Notes"
        if not dialogue:
            raise SummarizationError("Transcript content is empty; cannot generate meeting notes.")

        payload = {
            "model": self._model,
            "stream": False,
            "format": "json",
            "messages": [
                {
                    "role": "system",
                    "content": (
                        f"Summarize the meeting transcript in ISO 639-1 language '{target}'. "
                        'Return JSON: {"title": str, "summary": str, "key_points": [str], '
                        '"decisions": [str], "action_items": [{"task": str, "owner": str|null, "due": str|null}]}.'
                    ),
                },
                {"role": "user", "content": dialogue},
            ],
        }

        try:
            if self._http_client is not None:
                response = self._http_client.post(f"{self._base_url}/api/chat", json=payload)
            else:
                with httpx.Client(timeout=self._timeout) as client:
                    response = client.post(f"{self._base_url}/api/chat", json=payload)
            response.raise_for_status()
            data = response.json()
        except (httpx.ConnectError, httpx.TimeoutException, ConnectionError, TimeoutError) as exc:
            raise ProviderNotAvailableError(
                f"Cannot reach local Ollama server ({self._base_url}): {exc}"
            ) from exc
        except Exception as exc:
            raise SummarizationError(f"Local Ollama summarization failed: {exc}") from exc

        message = data.get("message", {}) if isinstance(data, dict) else {}
        raw_content = str(message.get("content", "")).strip()
        if not raw_content:
            raise SummarizationError("Local Ollama summarization response was empty.")

        return parse_memo_json(
            raw_content,
            default_title=default_title,
            target_language=target,
            provider=self.name,
            model=self._model,
            duration=transcript.duration,
        )


class ExtractiveOfflineSummarizer(SummarizerProvider):
    """Always-available deterministic offline summarizer (zero external dependencies)."""

    @property
    def name(self) -> str:
        return "local:extractive"

    @property
    def model_name(self) -> str:
        return "rule-based-v1"

    def is_available(self) -> bool:
        return True

    def summarize(
        self,
        transcript: TranscriptResult,
        *,
        target_language: str = DEFAULT_TARGET_LANGUAGE,
        title: str | None = None,
        translated_segments: list[TranslatedSegment] | None = None,
    ) -> MeetingMemo:
        target = validate_language_code(target_language, allow_auto=False)
        entries: list[tuple[str | None, str]] = []

        if translated_segments:
            for item in translated_segments:
                text = (item.translated_text or item.segment.text).strip()
                if text:
                    entries.append((item.segment.speaker, text))
        elif transcript.segments:
            for seg in transcript.segments:
                if seg.text.strip():
                    entries.append((seg.speaker, seg.text.strip()))
        elif transcript.text.strip():
            for line in transcript.text.splitlines():
                if line.strip():
                    entries.append((None, line.strip()))

        if not entries:
            raise SummarizationError("Transcript content is empty; cannot generate meeting notes.")

        key_points: list[str] = []
        decisions: list[str] = []
        action_items: list[ActionItem] = []

        for speaker, text in entries:
            lower = text.lower()
            prefix = f"[{speaker}] " if speaker else ""
            if any(cue in lower for cue in _DECISION_CUES):
                decisions.append(f"{prefix}{text}")
            if any(cue in lower for cue in _ACTION_CUES):
                action_items.append(ActionItem(task=text, owner=speaker))
            if len(key_points) < 8:
                key_points.append(f"{prefix}{text}")

        summary_sentences = [text for _, text in entries[:3]]
        summary = " ".join(summary_sentences)
        if len(entries) > 3:
            summary = f"{summary} (offline extractive summary from {len(entries)} segments)"

        return MeetingMemo(
            title=title or "Meeting Notes (Offline Extractive)",
            summary=summary,
            key_points=key_points,
            decisions=decisions,
            action_items=action_items,
            language=target,
            provider=self.name,
            model=self.model_name,
            duration=transcript.duration,
        )
