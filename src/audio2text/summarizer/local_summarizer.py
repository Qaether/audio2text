"""로컬 오프라인 미팅 메모 생성 프로바이더 (Ollama LLM + 결정론적 오프라인 추출기).

1) OllamaSummarizer: 로컬 Ollama 서버가 실행 중일 때 JSON 기반 고품질 요약 수행
2) ExtractiveOfflineSummarizer: 인터넷과 Ollama가 모두 없는 완전 오프라인 환경에서도
   규칙 기반 핵심 문장·결정 사항·액션 아이템 추출로 미팅 메모를 보장
"""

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
    "결정",
    "합의",
    "확정",
    "결론",
    "decided",
    "agreed",
    "confirm",
    "approved",
    "決定",
    "合意",
    "决定",
)

_ACTION_CUES: tuple[str, ...] = (
    "할 일",
    "진행",
    "준비",
    "공유",
    "보내",
    "작성",
    "확인해",
    "todo",
    "action",
    "follow up",
    "will ",
    "need to",
    "担当",
    "対応",
    "负责",
)


class OllamaSummarizer(SummarizerProvider):
    """로컬 Ollama API 기반 오프라인 미팅 메모 생성기."""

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
        default_title = title or "미팅 메모"
        if not dialogue:
            raise SummarizationError("미팅 메모를 생성할 회의 내용이 비어 있습니다.")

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
                f"로컬 Ollama 서버({self._base_url})에 연결할 수 없습니다: {exc}"
            ) from exc
        except Exception as exc:
            raise SummarizationError(f"로컬 Ollama 미팅 메모 생성 실패: {exc}") from exc

        message = data.get("message", {}) if isinstance(data, dict) else {}
        raw_content = str(message.get("content", "")).strip()
        if not raw_content:
            raise SummarizationError("로컬 Ollama 미팅 메모 응답이 비어 있습니다.")

        return parse_memo_json(
            raw_content,
            default_title=default_title,
            target_language=target,
            provider=self.name,
            model=self._model,
            duration=transcript.duration,
        )


class ExtractiveOfflineSummarizer(SummarizerProvider):
    """네트워크나 외부 LLM 없이도 항상 동작하는 결정론적 오프라인 추출 요약기."""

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
            raise SummarizationError("미팅 메모를 생성할 회의 내용이 비어 있습니다.")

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
            summary = f"{summary} (총 {len(entries)}개 발화 기록 기반 오프라인 요약)"

        return MeetingMemo(
            title=title or "미팅 메모 (오프라인 추출)",
            summary=summary,
            key_points=key_points,
            decisions=decisions,
            action_items=action_items,
            language=target,
            provider=self.name,
            model=self.model_name,
            duration=transcript.duration,
        )
