"""Mock-based unit tests for the OpenAI meeting notes summarizer."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from audio2text.exceptions import ProviderNotAvailableError, SummarizationError
from audio2text.models import TranscriptResult, TranscriptSegment
from audio2text.summarizer import MeetingMemo, OpenAISummarizer, create_summarizer


def _sample_meeting_transcript() -> TranscriptResult:
    return TranscriptResult(
        text="",
        segments=[
            TranscriptSegment(
                start=0.0,
                end=4.0,
                text="We confirmed the Phase 1 launch date for next Friday.",
                language="en",
                speaker="me",
            ),
            TranscriptSegment(
                start=4.5,
                end=9.0,
                text="I will write and share the API documentation by Wednesday.",
                language="en",
                speaker="remote",
            ),
        ],
        language="en",
        duration=9.0,
        provider="cloud:openai",
        model="gpt-transcribe",
    )


def test_openai_summarizer_parses_structured_json_and_renders_markdown(tmp_path: Path) -> None:
    payload = {
        "title": "Weekly Project Sync",
        "summary": "Confirmed Phase 1 launch date and API documentation plan.",
        "key_points": ["Launch schedule", "API documentation ownership"],
        "decisions": ["Launch Phase 1 next Friday"],
        "action_items": [{"task": "Write and share API docs", "owner": "remote", "due": "Wednesday"}],
    }

    seen_kwargs: list[dict[str, Any]] = []

    class _FakeCompletions:
        def create(self, **kwargs: Any) -> Any:
            seen_kwargs.append(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload, ensure_ascii=False)))]
            )

    summarizer = OpenAISummarizer(client=SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions())))
    assert summarizer.model_name == "gpt-6.1-terra"
    memo = summarizer.summarize(_sample_meeting_transcript(), target_language="ko")
    assert "temperature" not in seen_kwargs[-1]

    assert memo.title == "Weekly Project Sync"
    assert len(memo.decisions) == 1
    assert memo.action_items[0].owner == "remote"

    md = memo.to_markdown()
    assert "# Weekly Project Sync" in md
    assert "- [ ] Write and share API docs (Owner: remote, Due: Wednesday)" in md

    saved_path = memo.save_markdown(tmp_path / "memo.md")
    assert saved_path.is_file()
    restored = MeetingMemo.from_dict(memo.to_dict())
    assert restored.title == memo.title


def test_summarizer_error_cases() -> None:
    empty = TranscriptResult(text="", segments=[], language="ko", duration=0.0)
    with pytest.raises(SummarizationError):
        OpenAISummarizer(api_key="sk-test").summarize(empty, target_language="ko")

    unavail = create_summarizer(openai_api_key="")
    assert not unavail.is_available()
    with pytest.raises(ProviderNotAvailableError):
        unavail.summarize(_sample_meeting_transcript(), target_language="ko")
