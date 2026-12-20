"""독립 하이브리드 번역 모듈 (Phase 2)."""

from audio2text.translator.base import TranslationProvider
from audio2text.translator.hybrid import HybridTranslationProvider, create_translator
from audio2text.translator.local_translator import OllamaTranslator
from audio2text.translator.models import TranslatedSegment, TranslationResult
from audio2text.translator.openai_translator import OpenAITranslator

__all__ = [
    "HybridTranslationProvider",
    "OllamaTranslator",
    "OpenAITranslator",
    "TranslatedSegment",
    "TranslationProvider",
    "TranslationResult",
    "create_translator",
]
