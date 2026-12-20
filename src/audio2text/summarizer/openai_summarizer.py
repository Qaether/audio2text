"""OpenAI Chat Completions 기반 클라우드 미팅 메모 생성 프로바이더."""

from __future__ import annotations

from typing import Any

from audio2text.config import DEFAULT_TARGET_LANGUAGE, validate_language_code
from audio2text.exceptions import ProviderNotAvailableError, SummarizationError
from audio2text.models import TranscriptResult
from audio2text.summarizer.base import (
    SummarizerProvider,
    format_transcript_for_summary,
    parse_memo_json,
)
from audio2text.summarizer.models import MeetingMemo
from audio2text.translator.models import TranslatedSegment


def _supports_temperature(model: str) -> bool:
    """GPT-5/6 및 o-시리즈 추론 계열은 temperature 파라미터를 생략합니다."""
    lower = model.strip().lower()
    return not lower.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4"))


class OpenAISummarizer(SummarizerProvider):
    """OpenAI API 기반 구조화 미팅 메모 생성기."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = "gpt-6.1-terra",
        timeout: float = 60.0,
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
                "미팅 메모 생성을 위한 OPENAI_API_KEY가 설정되어 있지 않습니다."
            )
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ProviderNotAvailableError("'openai' 패키지가 설치되어 있지 않습니다.") from exc
        self._client = OpenAI(api_key=self._api_key, timeout=self._timeout)
        return self._client

    def summarize(
        self,
        transcript: TranscriptResult,
        *,
        target_language: str = DEFAULT_TARGET_LANGUAGE,
        title: str | None = None,
        translated_segments: list[TranslatedSegment] | None = None,
    ) -> MeetingMemo:
        target = validate_language_code(target_language, allow_auto=False)
        dialogue = format_transcript_for_summary(transcript, translated_segments)
        default_title = title or "미팅 메모"
        if not dialogue:
            raise SummarizationError("미팅 메모를 생성할 회의 내용이 비어 있습니다.")

        client = self._get_client()
        system_prompt = (
            "You are an expert executive assistant who writes clear, accurate meeting notes. "
            f"Write all output fields in ISO 639-1 language '{target}'. "
            "Respond strictly in JSON matching this schema: "
            '{"title": string, "summary": string, "key_points": [string], '
            '"decisions": [string], "action_items": [{"task": string, "owner": string|null, "due": string|null}]}. '
            "Never invent facts not present in the transcript."
        )

        try:
            import openai as openai_pkg

            conn_errors: tuple[type[BaseException], ...] = (
                openai_pkg.APIConnectionError,
                openai_pkg.APITimeoutError,
                openai_pkg.AuthenticationError,
            )
            api_errors: tuple[type[BaseException], ...] = (openai_pkg.APIError,)
        except ImportError:
            conn_errors = (ConnectionError, TimeoutError)
            api_errors = ()

        try:
            req_kwargs: dict[str, Any] = {
                "model": self._model,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": dialogue},
                ],
            }
            if _supports_temperature(self._model):
                req_kwargs["temperature"] = 0.2
            response = client.chat.completions.create(**req_kwargs)
            raw_content = response.choices[0].message.content if response.choices else ""
            if not raw_content:
                raise SummarizationError("OpenAI 미팅 메모 응답이 비어 있습니다.")
        except conn_errors as exc:
            raise ProviderNotAvailableError(f"OpenAI 미팅 메모 API 연결 실패: {exc}") from exc
        except api_errors as exc:
            raise SummarizationError(f"OpenAI 미팅 메모 API 오류: {exc}") from exc
        except (ProviderNotAvailableError, SummarizationError):
            raise
        except (ConnectionError, TimeoutError) as exc:
            raise ProviderNotAvailableError(f"네트워크 연결 실패: {exc}") from exc
        except Exception as exc:
            raise SummarizationError(f"OpenAI 미팅 메모 생성 중 오류: {exc}") from exc

        return parse_memo_json(
            str(raw_content),
            default_title=default_title,
            target_language=target,
            provider=self.name,
            model=self._model,
            duration=transcript.duration,
        )
