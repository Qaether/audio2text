"""미팅 메모 생성 프로바이더 추상 인터페이스 및 공통 유틸리티."""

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
    """STT 결과(또는 번역된 세그먼트 목록)를 요약 입력용 대화 로그 문자열로 변환합니다."""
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
) -> MeetingMemo:
    """LLM이 반환한 JSON 문자열을 MeetingMemo 데이터 모델로 안전하게 파싱합니다."""
    cleaned = raw_json.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()

    try:
        payload: dict[str, Any] = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise SummarizationError(f"미팅 메모 JSON 응답 파싱에 실패했습니다: {exc}") from exc

    if not isinstance(payload, dict):
        raise SummarizationError("미팅 메모 응답이 JSON 객체 형식이 아닙니다.")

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
        duration=duration,
    )


class SummarizerProvider(ABC):
    """미팅 메모 생성 프로바이더 추상 기반 클래스."""

    @property
    @abstractmethod
    def name(self) -> str:
        """프로바이더 식별자."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """사용 중인 모델 이름."""

    @abstractmethod
    def is_available(self) -> bool:
        """현재 환경에서 이 요약 프로바이더를 실행할 수 있는지 여부."""

    @abstractmethod
    def summarize(
        self,
        transcript: TranscriptResult,
        *,
        target_language: str = DEFAULT_TARGET_LANGUAGE,
        title: str | None = None,
        translated_segments: list[TranslatedSegment] | None = None,
    ) -> MeetingMemo:
        """회의 전사본을 구조화된 미팅 메모(MeetingMemo)로 요약합니다."""
