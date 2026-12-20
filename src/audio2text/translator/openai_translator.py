"""OpenAI Chat Completions 기반 클라우드 번역 프로바이더."""

from __future__ import annotations

from typing import Any

from audio2text.config import DEFAULT_TARGET_LANGUAGE, validate_language_code
from audio2text.exceptions import ProviderNotAvailableError, TranslationError
from audio2text.translator.base import TranslationProvider
from audio2text.translator.models import TranslationResult


def _supports_temperature(model: str) -> bool:
    """GPT-5/6 및 o-시리즈 추론 계열은 temperature 파라미터를 생략합니다."""
    lower = model.strip().lower()
    return not lower.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4"))


def _low_latency_reasoning_effort(model: str) -> str | None:
    """실시간 번역 지연을 최소화하기 위해 GPT-5.4+/6 계열에 저지연 reasoning_effort를 적용합니다."""
    lower = model.strip().lower()
    if lower.startswith(("gpt-5.4", "gpt-6")):
        return "none"
    if lower.startswith("gpt-5"):
        return "minimal"
    return None


class OpenAITranslator(TranslationProvider):
    """OpenAI API 기반 실시간·배치 텍스트 번역기."""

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
                "번역을 위한 OPENAI_API_KEY가 설정되어 있지 않습니다."
            )
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ProviderNotAvailableError("'openai' 패키지가 설치되어 있지 않습니다.") from exc

        self._client = OpenAI(api_key=self._api_key, timeout=self._timeout)
        return self._client

    def translate_text(
        self,
        text: str,
        *,
        target_language: str = DEFAULT_TARGET_LANGUAGE,
        source_language: str = "auto",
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
            f"Translate the user's utterance from {source_hint} into ISO 639-1 language '{target}'. "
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

        try:
            req_kwargs: dict[str, Any] = {
                "model": self._model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": cleaned},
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
                # 특정 스냅샷이 reasoning_effort 값을 지원하지 않으면 파라미터 없이 안전 재시도
                req_kwargs.pop("reasoning_effort", None)
                response = client.chat.completions.create(**req_kwargs)
            content = response.choices[0].message.content if response.choices else ""
            translated = str(content or "").strip()
            if not translated:
                raise TranslationError("OpenAI 번역 응답이 비어 있습니다.")
        except conn_errors as exc:
            raise ProviderNotAvailableError(f"OpenAI 번역 API 연결 실패(오프라인/인증): {exc}") from exc
        except api_errors as exc:
            raise TranslationError(f"OpenAI 번역 API 호출 오류: {exc}") from exc
        except (ProviderNotAvailableError, TranslationError):
            raise
        except (ConnectionError, TimeoutError) as exc:
            raise ProviderNotAvailableError(f"네트워크 연결 실패: {exc}") from exc
        except Exception as exc:
            raise TranslationError(f"OpenAI 번역 처리 중 오류가 발생했습니다: {exc}") from exc

        return TranslationResult(
            source_text=cleaned,
            translated_text=translated,
            source_language=source,
            target_language=target,
            provider=self.name,
            model=self._model,
        )
