"""OpenAI Chat Completions cloud translation provider."""

from __future__ import annotations

from typing import Any

from audio2text.config import DEFAULT_TARGET_LANGUAGE, validate_language_code
from audio2text.exceptions import ProviderNotAvailableError, TranslationError
from audio2text.translator.base import TranslationProvider, format_translation_context
from audio2text.translator.models import TranslationResult


def _supports_temperature(model: str) -> bool:
    """Omit temperature for GPT-5/6 and o-series reasoning families."""
    lower = model.strip().lower()
    return not lower.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4"))


def _low_latency_reasoning_effort(model: str) -> str | None:
    """Use minimal/none reasoning effort for low-latency real-time translation."""
    lower = model.strip().lower()
    if lower.startswith(("gpt-5.4", "gpt-6")):
        return "none"
    if lower.startswith("gpt-5"):
        return "minimal"
    return None


class OpenAITranslator(TranslationProvider):
    """Real-time and batch text translator powered by OpenAI."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = "gpt-6-luna",
        timeout: float = 30.0,
        client: Any | None = None,
    ) -> None:
        self._api_key = api_key.strip() if isinstance(api_key, str) and api_key.strip() else None
        self._model = model
        self._timeout = timeout
        self._client = client

    @property
    def name(self) -> str:
        return "cloud:openai"

    @property
    def model_name(self) -> str:
        return self._model

    def is_available(self) -> bool:
        if self._client is not None:
            return True
        if not self._api_key:
            return False
        try:
            import openai  # noqa: F401

            return True
        except ImportError:
            return False

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self._api_key:
            raise ProviderNotAvailableError(
                "OPENAI_API_KEY is not set for translation."
            )
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ProviderNotAvailableError("'openai' package is not installed.") from exc

        self._client = OpenAI(api_key=self._api_key, timeout=self._timeout)
        return self._client

    def translate_text(
        self,
        text: str,
        *,
        target_language: str = DEFAULT_TARGET_LANGUAGE,
        source_language: str = "auto",
        context: list[tuple[str, str]] | None = None,
    ) -> TranslationResult:
        target = validate_language_code(target_language, allow_auto=False)
        source = validate_language_code(source_language, allow_auto=True)
        cleaned = text.strip()
        if not cleaned:
            return TranslationResult(
                source_text="",
                translated_text="",
                source_language=source,
                target_language=target,
                provider=self.name,
                model=self._model,
            )

        if source == target:
            return TranslationResult(
                source_text=cleaned,
                translated_text=cleaned,
                source_language=source,
                target_language=target,
                provider="passthrough",
                model="identity",
            )

        client = self._get_client()
        source_hint = "auto-detected source language" if source == "auto" else f"ISO language '{source}'"
        system_prompt = (
            "You are a precise real-time meeting interpreter. "
            f"The input comes from live speech recognition (ASR) in {source_hint} and may contain "
            "phonetic misrecognitions, homophone typos, or broken spacing. "
            "Using any prior context provided, silently correct obvious ASR mistakes in your understanding, "
            f"then translate ONLY the new utterance naturally into ISO 639-1 language '{target}'. "
            "Output ONLY the translated text without explanations, quotes, or prefixes. "
            "Preserve technical terms, numbers, and names accurately."
        )

        try:
            import openai as openai_pkg

            conn_errors: tuple[type[BaseException], ...] = (
                openai_pkg.APIConnectionError,
                openai_pkg.APITimeoutError,
                openai_pkg.AuthenticationError,
            )
            bad_request_error: tuple[type[BaseException], ...] = (openai_pkg.BadRequestError,)
            api_errors: tuple[type[BaseException], ...] = (openai_pkg.APIError,)
        except ImportError:
            conn_errors = (ConnectionError, TimeoutError)
            bad_request_error = ()
            api_errors = ()

        context_block = format_translation_context(context)
        user_content = f"{context_block}\n{cleaned}" if context_block else cleaned

        try:
            req_kwargs: dict[str, Any] = {
                "model": self._model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
            }
            if _supports_temperature(self._model):
                req_kwargs["temperature"] = 0.1
            effort = _low_latency_reasoning_effort(self._model)
            if effort is not None:
                req_kwargs["reasoning_effort"] = effort

            try:
                response = client.chat.completions.create(**req_kwargs)
            except bad_request_error:
                if "reasoning_effort" not in req_kwargs:
                    raise
                req_kwargs.pop("reasoning_effort", None)
                response = client.chat.completions.create(**req_kwargs)
            content = response.choices[0].message.content if response.choices else ""
            translated = str(content or "").strip()
            if not translated:
                raise TranslationError("OpenAI translation response was empty.")
        except conn_errors as exc:
            raise ProviderNotAvailableError(
                f"OpenAI translation API connection/authentication failed: {exc}"
            ) from exc
        except api_errors as exc:
            raise TranslationError(f"OpenAI translation API error: {exc}") from exc
        except (ProviderNotAvailableError, TranslationError):
            raise
        except (ConnectionError, TimeoutError) as exc:
            raise ProviderNotAvailableError(f"Network connection failed: {exc}") from exc
        except Exception as exc:
            raise TranslationError(f"OpenAI translation failed: {exc}") from exc

        return TranslationResult(
            source_text=cleaned,
            translated_text=translated,
            source_language=source,
            target_language=target,
            provider=self.name,
            model=self._model,
        )
