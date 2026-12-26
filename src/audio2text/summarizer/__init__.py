"""OpenAI meeting notes summarizer package and factory."""

from __future__ import annotations

from pathlib import Path

from audio2text.config import load_env_values
from audio2text.summarizer.base import SummarizerProvider
from audio2text.summarizer.models import ActionItem, MeetingMemo
from audio2text.summarizer.openai_summarizer import OpenAISummarizer
from audio2text.summarizer.templates import (
    DEFAULT_NOTE_TEMPLATE_ID,
    DEFAULT_NOTE_TEMPLATES,
    NoteTemplate,
    list_note_templates,
    resolve_note_template,
)


def create_summarizer(
    *,
    env_dir: str | Path | None = None,
    openai_api_key: str | None = None,
    openai_model: str | None = None,
    timeout: float = 60.0,
) -> SummarizerProvider:
    """Create an OpenAI meeting notes summarizer."""
    env = load_env_values(env_dir)
    api_key = openai_api_key if openai_api_key is not None else (env.get("OPENAI_API_KEY", "").strip() or None)
    model = (
        openai_model
        or env.get("AUDIO2TEXT_OPENAI_SUMMARY_MODEL", "").strip()
        or env.get("AUDIO2TEXT_OPENAI_CHAT_MODEL", "").strip()
        or "gpt-6.1-terra"
    )
    return OpenAISummarizer(api_key=api_key, model=model, timeout=timeout)


__all__ = [
    "ActionItem",
    "DEFAULT_NOTE_TEMPLATE_ID",
    "DEFAULT_NOTE_TEMPLATES",
    "MeetingMemo",
    "NoteTemplate",
    "OpenAISummarizer",
    "SummarizerProvider",
    "create_summarizer",
    "list_note_templates",
    "resolve_note_template",
]
