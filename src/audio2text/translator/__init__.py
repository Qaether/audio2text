"""OpenAI translation provider package and factory."""

from __future__ import annotations

from pathlib import Path

from audio2text.config import load_env_values
from audio2text.translator.base import TranslationProvider, format_translation_context
from audio2text.translator.models import TranslatedSegment, TranslationResult
from audio2text.translator.openai_translator import OpenAITranslator


def create_translator(
    *,
    env_dir: str | Path | None = None,
    openai_api_key: str | None = None,
    openai_model: str | None = None,
    timeout: float = 30.0,
) -> TranslationProvider:
    """Create an OpenAI translation provider."""
    env = load_env_values(env_dir)
    api_key = openai_api_key if openai_api_key is not None else (env.get("OPENAI_API_KEY", "").strip() or None)
    model = (
        openai_model
        or env.get("AUDIO2TEXT_OPENAI_TRANSLATE_MODEL", "").strip()
        or env.get("AUDIO2TEXT_OPENAI_CHAT_MODEL", "").strip()
        or "gpt-6-luna"
    )
    return OpenAITranslator(api_key=api_key, model=model, timeout=timeout)


__all__ = [
    "OpenAITranslator",
    "TranslatedSegment",
    "TranslationProvider",
    "TranslationResult",
    "create_translator",
    "format_translation_context",
]
