"""Data contracts for the standalone translation module."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from audio2text.models import TranscriptSegment


@dataclass(slots=True)
class TranslationResult:
    """Result of translating a single text string."""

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
    """Original TranscriptSegment paired with its translated text."""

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
