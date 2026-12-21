"""Phase 2 독립 번역 모듈(OpenAI / Ollama / Hybrid) 단위 테스트."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from audio2text.exceptions import ConfigError, OfflineFallbackError, ProviderNotAvailableError
from audio2text.models import TranscriptResult, TranscriptSegment
from audio2text.translator.hybrid import HybridTranslationProvider, create_translator
from audio2text.translator.local_translator import OllamaTranslator
from audio2text.translator.openai_translator import OpenAITranslator


def test_openai_translator_and_segment_passthrough() -> None:
    seen_kwargs: list[dict[str, Any]] = []

    class _FakeCompletions:
        def create(self, **kwargs: Any) -> Any:
            seen_kwargs.append(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="안녕하세요, 회의를 시작합시다."))]
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    translator = OpenAITranslator(client=fake_client)
    assert translator.model_name == "gpt-6-luna"

    res = translator.translate_text("Hello, let's start the meeting.", target_language="ko", source_language="en")
    assert res.translated_text == "안녕하세요, 회의를 시작합시다."
    assert res.target_language == "ko"
    assert res.provider == "cloud:openai"
    # GPT-5.4 계열은 temperature 파라미터를 생략하고 저지연 reasoning_effort='none'을 적용해야 함
    assert "temperature" not in seen_kwargs[-1]
    assert seen_kwargs[-1].get("reasoning_effort") == "none"

    # 원문과 타겟 언어가 동일하면 API 호출 없이 passthrough
    same_seg = TranscriptSegment(start=0.0, end=1.0, text="이미 한국어입니다.", language="ko")
    t_seg = translator.translate_segment(same_seg, target_language="ko")
    assert t_seg.provider == "passthrough"
    assert t_seg.translated_text == "이미 한국어입니다."

    # TranscriptResult 전체 번역 (unknown 및 전체 언어명도 auto로 안전 처리되어야 함)
    transcript = TranscriptResult(
        text="Good morning.",
        segments=[
            TranscriptSegment(start=0.0, end=1.2, text="Good morning.", language="unknown"),
            TranscriptSegment(start=1.3, end=2.5, text="Let's review the plan.", language="english"),
        ],
        language="unknown",
        duration=2.5,
    )
    translated_list = translator.translate_transcript(transcript, target_language="ko")
    assert len(translated_list) == 2
    assert translated_list[0].translated_text == "안녕하세요, 회의를 시작합시다."


def test_ollama_translator_and_hybrid_fallback() -> None:
    class _FakeHttpResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {"message": {"content": "오늘 일정을 확인하겠습니다."}}

    class _FakeHttpClient:
        def post(self, url: str, json: dict[str, Any]) -> _FakeHttpResponse:
            assert url.endswith("/api/chat")
            return _FakeHttpResponse()

    class _OfflineOpenAICompletions:
        def create(self, **kwargs: Any) -> Any:
            raise ConnectionError("offline")

    cloud_offline = OpenAITranslator(
        client=SimpleNamespace(chat=SimpleNamespace(completions=_OfflineOpenAICompletions()))
    )
    local_ollama = OllamaTranslator(http_client=_FakeHttpClient())
    fallback_events: list[str] = []

    hybrid = HybridTranslationProvider(
        cloud_offline,
        local_ollama,
        on_fallback=lambda reason, _: fallback_events.append(reason),
    )
    res = hybrid.translate_text("Let's check today's schedule.", target_language="ko", source_language="en")
    assert res.provider == "local:ollama"
    assert res.translated_text == "오늘 일정을 확인하겠습니다."
    assert len(fallback_events) == 1


def test_translation_error_cases() -> None:
    unavailable_cloud = OpenAITranslator(api_key=None)
    assert not unavailable_cloud.is_available()
    with pytest.raises(ProviderNotAvailableError):
        unavailable_cloud.translate_text("hello", target_language="ko")

    class _BrokenOllama:
        def post(self, url: str, json: dict[str, Any]) -> Any:
            raise ConnectionError("ollama down")

    hybrid_fail = HybridTranslationProvider(
        unavailable_cloud,
        OllamaTranslator(http_client=_BrokenOllama()),
    )
    with pytest.raises(OfflineFallbackError):
        hybrid_fail.translate_text("hello", target_language="ko")

    with pytest.raises(ConfigError):
        create_translator(mode="unknown")


def test_openai_translator_injects_sliding_context_prompt() -> None:
    captured_messages: list[Any] = []

    class _FakeResp:
        class _Choice:
            class _Msg:
                content = "그래서 일정이 다음 주로 미뤄졌습니다."

            message = _Msg()

        choices = [_Choice()]

    class _FakeCompletions:
        def create(self, **kwargs: Any) -> Any:
            captured_messages.append(kwargs["messages"])
            return _FakeResp()

    class _FakeChat:
        completions = _FakeCompletions()

    class _FakeClient:
        chat = _FakeChat()

    tr = OpenAITranslator(client=_FakeClient(), model="gpt-6-luna")
    res = tr.translate_text(
        "so the schedule was pushed to next week.",
        target_language="ko",
        source_language="en",
        context=[("The client requested changes", "고객이 변경을 요청했습니다")],
    )
    assert res.translated_text == "그래서 일정이 다음 주로 미뤄졌습니다."
    user_msg = captured_messages[0][1]["content"]
    assert "The client requested changes" in user_msg
    assert "so the schedule was pushed to next week." in user_msg
