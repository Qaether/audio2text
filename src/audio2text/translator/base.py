"""번역 프로바이더 추상 인터페이스.

단독 문자열 번역, TranscriptSegment 번역, TranscriptResult 전체 번역을 지원하며
STT 모듈과 독립적으로 떼어내어 사용할 수 있습니다.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from audio2text.config import DEFAULT_TARGET_LANGUAGE, validate_language_code
from audio2text.exceptions import ConfigError
from audio2text.models import TranscriptResult, TranscriptSegment
from audio2text.translator.models import TranslatedSegment, TranslationResult


def _normalize_source_language(raw_language: str | None) -> str:
    """세그먼트 언어 값('unknown', None, 전체 언어명 등)을 번역용 ISO 코드 또는 'auto'로 정규화합니다."""
    if not raw_language:
        return "auto"
    cleaned = raw_language.strip().lower()
    if not cleaned or cleaned == "unknown":
        return "auto"
    try:
        return validate_language_code(cleaned, allow_auto=True)
    except ConfigError:
        return "auto"


class TranslationProvider(ABC):
    """번역 프로바이더 추상 기반 클래스."""

    @property
    @abstractmethod
    def name(self) -> str:
        """프로바이더 식별자 (예: 'cloud:openai', 'local:ollama')."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """사용 중인 모델 이름."""

    @abstractmethod
    def is_available(self) -> bool:
        """현재 환경에서 이 번역 프로바이더를 실행할 수 있는지 여부."""

    @abstractmethod
    def translate_text(
        self,
        text: str,
        *,
        target_language: str = DEFAULT_TARGET_LANGUAGE,
        source_language: str = "auto",
    ) -> TranslationResult:
        """단일 텍스트를 지정한 ISO 639-1 타겟 언어로 번역합니다."""

    def translate_segment(
        self,
        segment: TranscriptSegment,
        *,
        target_language: str = DEFAULT_TARGET_LANGUAGE,
    ) -> TranslatedSegment:
        """단일 TranscriptSegment를 번역합니다."""
        target = validate_language_code(target_language, allow_auto=False)
        src_lang = _normalize_source_language(segment.language)
        # 원문 언어와 타겟 언어가 동일하면 불필요한 번역 호출 생략
        if src_lang == target or not segment.text.strip():
            return TranslatedSegment(
                segment=segment,
                translated_text=segment.text,
                target_language=target,
                provider="passthrough",
                model="identity",
            )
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
        """TranscriptResult의 모든 세그먼트를 순차 번역합니다."""
        target = validate_language_code(target_language, allow_auto=False)
        return [
            self.translate_segment(segment, target_language=target)
            for segment in result.segments
            if segment.text.strip()
        ]
