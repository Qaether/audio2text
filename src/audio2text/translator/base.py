"""Abstract interface for standalone translation providers."""

from __future__ import annotations

from abc import ABC, abstractmethod

from audio2text.config import DEFAULT_TARGET_LANGUAGE, validate_language_code
from audio2text.exceptions import ConfigError
from audio2text.models import TranscriptResult, TranscriptSegment
from audio2text.translator.models import TranslatedSegment, TranslationResult


def _normalize_source_language(raw_language: str | None) -> str:
    """Normalize segment language values ('unknown', None, full names) to ISO code or 'auto'."""
    if not raw_language:
        return "auto"
    cleaned = raw_language.strip().lower()
    if not cleaned or cleaned == "unknown":
        return "auto"
    try:
        return validate_language_code(cleaned, allow_auto=True)
    except ConfigError:
        return "auto"


def format_translation_context(context: list[tuple[str, str]] | None) -> str:
    """Format the most recent (source, translation) pair into a compact prompt hint."""
    if not context:
        return ""
    src, tr = context[-1]
    s = (src or "").strip()[-100:]
    t = (tr or "").strip()[-100:]
    if not s:
        return ""
    if t:
        return f"Prior line (context only, do not repeat): {s} => {t}\nTranslate only:"
    return f"Prior line (context only, do not repeat): {s}\nTranslate only:"


class TranslationProvider(ABC):
    """Abstract base class for pluggable translation providers."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Provider identifier (e.g., 'cloud:openai', 'local:ollama')."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Active model name."""

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if this translator can run in the current environment."""

    @abstractmethod
    def translate_text(
        self,
        text: str,
        *,
        target_language: str = DEFAULT_TARGET_LANGUAGE,
        source_language: str = "auto",
        context: list[tuple[str, str]] | None = None,
    ) -> TranslationResult:
        """Translate a single string into the specified ISO 639-1 target language."""

    def translate_segment(
        self,
        segment: TranscriptSegment,
        *,
        target_language: str = DEFAULT_TARGET_LANGUAGE,
        context: list[tuple[str, str]] | None = None,
    ) -> TranslatedSegment:
        """Translate a single TranscriptSegment."""
        target = validate_language_code(target_language, allow_auto=False)
        src_lang = _normalize_source_language(segment.language)
        if src_lang == target or not segment.text.strip():
            return TranslatedSegment(
                segment=segment,
                translated_text=segment.text,
                target_language=target,
                provider="passthrough",
                model="identity",
            )
        if context:
            try:
                translated = self.translate_text(
                    segment.text,
                    target_language=target,
                    source_language=src_lang,
                    context=context,
                )
            except TypeError:
                translated = self.translate_text(
                    segment.text,
                    target_language=target,
                    source_language=src_lang,
                )
        else:
            translated = self.translate_text(
                segment.text,
                target_language=target,
                source_language=src_lang,
            )
        return TranslatedSegment(
            segment=segment,
            translated_text=translated.translated_text,
            target_language=target,
            provider=translated.provider,
            model=translated.model,
        )

    def translate_transcript(
        self,
        result: TranscriptResult,
        *,
        target_language: str = DEFAULT_TARGET_LANGUAGE,
    ) -> list[TranslatedSegment]:
        """Translate all non-empty segments in a TranscriptResult."""
        target = validate_language_code(target_language, allow_auto=False)
        return [
            self.translate_segment(segment, target_language=target)
            for segment in result.segments
            if segment.text.strip()
        ]
