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
        "title": "주간 프로젝트 회의",
        "summary": "1단계 출시 일정과 API 문서화 계획을 확정했습니다.",
        "key_points": ["출시 일정 논의", "API 문서화 담당 배정"],
        "decisions": ["다음 주 금요일 1단계 출시 확정"],
        "action_items": [{"task": "API 문서 작성 및 공유", "owner": "remote", "due": "수요일"}],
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

    assert memo.title == "주간 프로젝트 회의"
    assert len(memo.decisions) == 1
    assert memo.action_items[0].owner == "remote"

    md = memo.to_markdown()
    assert "# 주간 프로젝트 회의" in md
    assert "- [ ] API 문서 작성 및 공유 (담당: remote, 기한: 수요일)" in md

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
    memo = chain.summarize(transcript, target_language="ko", title="오프라인 회의")
    assert memo.provider == "local:extractive"
    assert memo.title == "오프라인 회의"
    assert len(memo.decisions) >= 1
    assert len(memo.action_items) >= 1
    assert "## 결정 사항" in memo.to_markdown()


def test_summarizer_rejects_empty_transcript() -> None:
    empty = TranscriptResult(text="", segments=[], language="ko", duration=0.0)
    with pytest.raises(SummarizationError):
        ExtractiveOfflineSummarizer().summarize(empty, target_language="ko")

    assert create_summarizer(mode="auto", openai_api_key=None).is_available()
