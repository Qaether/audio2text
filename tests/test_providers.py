"""Mock 기반 Local / OpenAI / Hybrid STT 프로바이더 단위 테스트."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from audio2text.audio.loader import AudioLoader
from audio2text.config import TranscribeConfig
from audio2text.exceptions import (
    OfflineFallbackError,
    ProviderExecutionError,
    ProviderNotAvailableError,
)
from audio2text.models import TranscriptResult, TranscriptSegment
from audio2text.providers.base import STTProvider
from audio2text.providers.hybrid import HybridSTTProvider, create_stt_provider
from audio2text.providers.local_whisper import LocalWhisperProvider
from audio2text.providers.openai_api import OpenAIProvider


def _make_wav(path: Path, duration_sec: float = 1.0) -> Path:
    sr = 16000
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False)
    samples = (0.2 * np.sin(2 * np.pi * 300.0 * t)).astype(np.float32)
    AudioLoader.write_wav(samples, path, sample_rate=sr)
    return path


class _DummyProvider(STTProvider):
    def __init__(
        self,
        name: str,
        *,
        available: bool = True,
        result_text: str = "ok",
        error: Exception | None = None,
    ) -> None:
        self._name = name
        self._available = available
        self._result_text = result_text
        self._error = error

    @property
    def name(self) -> str:
        return self._name

    @property
    def model_name(self) -> str:
        return "dummy-model"

    def is_available(self) -> bool:
        return self._available

    def transcribe_file(
        self,
        audio_path: str | Path,
        *,
        language: str = "auto",
        prompt: str | None = None,
    ) -> TranscriptResult:
        if self._error is not None:
            raise self._error
        return TranscriptResult(
            text=self._result_text,
            segments=[TranscriptSegment(start=0.0, end=1.0, text=self._result_text, language="en")],
            language="en",
            duration=1.0,
            provider=self._name,
            model=self.model_name,
            source_path=str(audio_path),
        )


def test_local_whisper_provider_with_mock_model(tmp_path: Path) -> None:
    wav_path = _make_wav(tmp_path / "hello.wav", duration_sec=1.5)

    class _FakeWhisperModel:
        def __init__(self, model_size: str, **kwargs: Any) -> None:
            self.model_size = model_size
            self.kwargs = kwargs

        def transcribe(self, audio: Any, **kwargs: Any) -> tuple[list[Any], Any]:
            seg = SimpleNamespace(start=0.0, end=1.2, text=" Hello world ", avg_logprob=-0.1)
            info = SimpleNamespace(language="en", language_probability=0.98, duration=1.5)
            return [seg], info

    provider = LocalWhisperProvider(
        model_size="tiny",
        device="cpu",
        compute_type="int8",
        model_factory=_FakeWhisperModel,
    )
    assert provider.is_available()
    result = provider.transcribe_file(wav_path, language="en")
    assert result.provider == "local:faster-whisper"
    assert result.language == "en"
    assert result.text == "Hello world"
    assert len(result.segments) == 1
    assert result.segments[0].confidence is not None

    # PCM 직접 변환도 지원해야 함
    pcm_result = provider.transcribe_pcm(np.zeros(16000, dtype=np.float32), sample_rate=16000)
    assert pcm_result.text == "Hello world"
    assert pcm_result.source_path is None


def test_openai_provider_with_mock_client_and_chunking(tmp_path: Path) -> None:
    wav_path = _make_wav(tmp_path / "meeting.wav", duration_sec=4.0)
    calls: list[dict[str, Any]] = []

    class _FakeTranscriptions:
        def create(self, **kwargs: Any) -> dict[str, Any]:
            calls.append(kwargs)
            idx = len(calls)
            return {
                "language": "ja",
                "duration": 2.0,
                "text": f"chunk {idx}",
                "segments": [{"start": 0.1, "end": 1.5, "text": f"chunk {idx}"}],
            }

    fake_client = SimpleNamespace(audio=SimpleNamespace(transcriptions=_FakeTranscriptions()))

    # chunk_duration_seconds=2.0으로 설정해 4초 파일이 자동 청킹 및 오프셋 보정되는지 검증
    provider = OpenAIProvider(
        model="whisper-1",
        chunk_duration_seconds=2.0,
        client=fake_client,
    )
    result = provider.transcribe_file(wav_path, language="ja")
    assert len(calls) >= 2
    assert result.provider == "cloud:openai"
    assert result.language == "ja"
    assert len(result.segments) >= 2
    # 두 번째 청크의 타임스탬프가 오프셋만큼 증가해야 함
    assert result.segments[1].start > result.segments[0].end


    # PCM 직접 변환도 인메모리 WAV로 동작해야 함 (디스크 임시 파일 없음)
    pcm = (0.2 * np.sin(2 * np.pi * 440.0 * np.linspace(0, 1.0, 16000))).astype(np.float32)
    pcm_result = provider.transcribe_pcm(pcm, sample_rate=16000, language="ja")
    assert pcm_result.provider == "cloud:openai"
    assert pcm_result.source_path is None
    assert isinstance(calls[-1]["file"], tuple)
    assert calls[-1]["file"][0] == "chunk.wav"


def test_openai_provider_connection_error_raises_not_available(tmp_path: Path) -> None:
    wav_path = _make_wav(tmp_path / "offline.wav", duration_sec=1.0)

    class _FailingTranscriptions:
        def create(self, **kwargs: Any) -> dict[str, Any]:
            raise ConnectionError("network unreachable")

    fake_client = SimpleNamespace(audio=SimpleNamespace(transcriptions=_FailingTranscriptions()))
    provider = OpenAIProvider(client=fake_client)

    with pytest.raises(ProviderNotAvailableError):
        provider.transcribe_file(wav_path)


def test_hybrid_provider_auto_fallback_and_double_failure(tmp_path: Path) -> None:
    wav_path = _make_wav(tmp_path / "fallback.wav")
    fallback_reasons: list[str] = []

    primary = _DummyProvider(
        "cloud:openai",
        available=True,
        error=ProviderNotAvailableError("오프라인 상태"),
    )
    fallback = _DummyProvider("local:faster-whisper", available=True, result_text="로컬 복구 성공")

    hybrid = HybridSTTProvider(
        primary,
        fallback,
        on_fallback=lambda reason, _: fallback_reasons.append(reason),
    )
    res = hybrid.transcribe_file(wav_path)
    assert res.text == "로컬 복구 성공"
    assert res.provider == "local:faster-whisper"
    assert len(fallback_reasons) == 1

    # 둘 다 실패하면 OfflineFallbackError 발생
    both_fail = HybridSTTProvider(
        _DummyProvider("cloud:openai", error=ProviderNotAvailableError("no net")),
        _DummyProvider("local:faster-whisper", error=ProviderExecutionError("oom")),
    )
    with pytest.raises(OfflineFallbackError) as exc_info:
        both_fail.transcribe_file(wav_path)
    assert exc_info.value.primary_error is not None
    assert exc_info.value.fallback_error is not None


def test_create_stt_provider_modes() -> None:
    assert isinstance(create_stt_provider(TranscribeConfig(mode="local")), LocalWhisperProvider)
    assert isinstance(create_stt_provider(TranscribeConfig(mode="openai")), OpenAIProvider)
    assert isinstance(create_stt_provider(TranscribeConfig(mode="auto")), HybridSTTProvider)
