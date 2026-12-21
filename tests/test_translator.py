"""Mock-based unit tests for the OpenAI translation module."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from audio2text.exceptions import ProviderNotAvailableError
from audio2text.models import TranscriptResult, TranscriptSegment
from audio2text.translator import OpenAITranslator, create_translator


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
    assert "temperature" not in seen_kwargs[-1]
    assert seen_kwargs[-1].get("reasoning_effort") == "none"

    # Same-language passthrough skips API call
    same_seg = TranscriptSegment(start=0.0, end=1.0, text="이미 한국어입니다.", language="ko")
    t_seg = translator.translate_segment(same_seg, target_language="ko")
    assert t_seg.provider == "passthrough"
    assert t_seg.translated_text == "이미 한국어입니다."

    # Unknown and full language names normalize safely to auto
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


def test_translation_error_cases() -> None:
    unavailable_cloud = create_translator(openai_api_key="")
    assert not unavailable_cloud.is_available()
    with pytest.raises(ProviderNotAvailableError):
        unavailable_cloud.translate_text("hello", target_language="ko")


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
    sys_msg = captured_messages[0][0]["content"]
    user_msg = captured_messages[0][1]["content"]
    assert "speech recognition (ASR)" in sys_msg
    assert "The client requested changes" in user_msg
    assert "so the schedule was pushed to next week." in user_msg
