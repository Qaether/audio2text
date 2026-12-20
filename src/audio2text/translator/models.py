"""독립 번역 모듈 전용 데이터 계약."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from audio2text.models import TranscriptSegment


@dataclass(slots=True)
class TranslationResult:
    """단일 텍스트 번역 결과."""

    source_text: str
    translated_text: str
    source_language: str
    target_language: str
    provider: str
    model: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_text": self.source_text,
            "translated_text": self.translated_text,
            "source_language": self.source_language,
            "target_language": self.target_language,
            "provider": self.provider,
            "model": self.model,
        }


@dataclass(slots=True)
class TranslatedSegment:
    """원문 TranscriptSegment에 번역 결과를 결합한 세그먼트."""

    segment: TranscriptSegment
    translated_text: str
    target_language: str
    provider: str
    model: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment": self.segment.to_dict(),
            "translated_text": self.translated_text,
            "target_language": self.target_language,
            "provider": self.provider,
            "model": self.model,
        }
