"""Mock-based unit tests for the OpenAI STT provider and factory."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from audio2text.audio.loader import AudioLoader
from audio2text.config import TranscribeConfig
from audio2text.exceptions import ProviderNotAvailableError
from audio2text.providers import OpenAIProvider, create_stt_provider


def _make_wav(path: Path, duration_sec: float = 1.0) -> Path:
    sr = 16000
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False)
    samples = (0.2 * np.sin(2 * np.pi * 300.0 * t)).astype(np.float32)
    AudioLoader.write_wav(samples, path, sample_rate=sr)
    return path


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
    assert result.segments[1].start > result.segments[0].end

    # In-memory WAV PCM upload without disk I/O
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


def test_create_stt_provider_returns_openai() -> None:
    provider = create_stt_provider(TranscribeConfig(openai_model="gpt-transcribe"))
    assert isinstance(provider, OpenAIProvider)
    assert provider.model_name == "gpt-transcribe"
