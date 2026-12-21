"""Offline local translation provider powered by the Ollama HTTP API."""

from __future__ import annotations

from typing import Any

import httpx

from audio2text.config import DEFAULT_TARGET_LANGUAGE, validate_language_code
from audio2text.exceptions import ProviderNotAvailableError, TranslationError
from audio2text.translator.base import TranslationProvider, format_translation_context
from audio2text.translator.models import TranslationResult


class OllamaTranslator(TranslationProvider):
    """Offline translator powered by a local Ollama server."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "qwen2.5:7b",
        timeout: float = 45.0,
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
        if not cleaned or source == target:
            return TranslationResult(
                source_text=cleaned,
                translated_text=cleaned,
                source_language=source,
                target_language=target,
                provider="passthrough" if cleaned else self.name,
                model="identity" if cleaned else self._model,
            )

        context_block = format_translation_context(context)
        user_content = f"{context_block}\n{cleaned}" if context_block else cleaned

        payload = {
            "model": self._model,
            "stream": False,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        f"Translate the input meeting utterance into ISO 639-1 language '{target}'. "
                        "Output ONLY the translation without extra commentary."
                    ),
                },
                {"role": "user", "content": user_content},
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
                f"Cannot reach local Ollama server ({self._base_url}): {exc}"
            ) from exc
        except Exception as exc:
            raise TranslationError(f"Local Ollama translation request failed: {exc}") from exc

        message = data.get("message", {}) if isinstance(data, dict) else {}
        translated = str(message.get("content", "")).strip()
        if not translated:
            raise TranslationError("Local Ollama translation response was empty.")

        return TranslationResult(
            source_text=cleaned,
            translated_text=translated,
            source_language=source,
            target_language=target,
            provider=self.name,
            model=self._model,
        )
