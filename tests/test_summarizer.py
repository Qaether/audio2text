"""Phase 2 독립 미팅 메모 생성 모듈(OpenAI / Ollama / Extractive / Hybrid) 단위 테스트."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from audio2text.exceptions import SummarizationError
from audio2text.models import TranscriptResult, TranscriptSegment
from audio2text.summarizer.hybrid import HybridSummarizerProvider, create_summarizer
from audio2text.summarizer.local_summarizer import ExtractiveOfflineSummarizer, OllamaSummarizer
from audio2text.summarizer.models import MeetingMemo
from audio2text.summarizer.openai_summarizer import OpenAISummarizer


def _sample_meeting_transcript() -> TranscriptResult:
    return TranscriptResult(
        text="",
        segments=[
            TranscriptSegment(
                start=0.0,
                end=4.0,
                text="프로젝트 1단계 출시 일정을 다음 주 금요일로 확정했습니다.",
                language="ko",
                speaker="me",
            ),
            TranscriptSegment(
                start=4.5,
                end=9.0,
                text="API 문서 작성을 수요일까지 진행해서 팀에 공유하겠습니다.",
                language="ko",
                speaker="remote",
            ),
        ],
        language="ko",
        duration=9.0,
        provider="local:faster-whisper",
        model="small",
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


def test_extractive_offline_summarizer_and_hybrid_chain() -> None:
    transcript = _sample_meeting_transcript()

    # OpenAI 키 없음 + Ollama 장애 상황에서도 오프라인 추출기로 안전하게 폴백
    class _DownOllama:
        def post(self, url: str, json: dict[str, Any]) -> Any:
            raise ConnectionError("ollama down")

    chain = HybridSummarizerProvider(
        [
            OpenAISummarizer(api_key=None),
            OllamaSummarizer(http_client=_DownOllama()),
            ExtractiveOfflineSummarizer(),
        ]
    )
    memo = chain.summarize(transcript, target_language="ko", title="Offline Meeting")
    assert memo.provider == "local:extractive"
    assert memo.title == "Offline Meeting"
    assert len(memo.decisions) >= 1
    assert len(memo.action_items) >= 1
    assert "## Decisions" in memo.to_markdown()


def test_summarizer_rejects_empty_transcript() -> None:
    empty = TranscriptResult(text="", segments=[], language="ko", duration=0.0)
    with pytest.raises(SummarizationError):
        ExtractiveOfflineSummarizer().summarize(empty, target_language="ko")

    assert create_summarizer(mode="auto", openai_api_key=None).is_available()
