"""Phase 1 공통 데이터 모델 및 설정 검증 단위 테스트."""

from __future__ import annotations

from pathlib import Path

import pytest

from audio2text.config import (
    DEFAULT_SOURCE_LANGUAGE_PRESETS,
    DEFAULT_TARGET_LANGUAGE,
    DEFAULT_TARGET_LANGUAGE_PRESETS,
    TranscribeConfig,
    load_env_values,
    validate_language_code,
)
from audio2text.exceptions import ConfigError
from audio2text.models import AudioChunk, AudioInfo, TranscriptResult, TranscriptSegment


def test_validate_language_code_supports_extensible_iso_codes() -> None:
    assert validate_language_code("auto") == "auto"
    assert validate_language_code("EN") == "en"
    assert validate_language_code("ja") == "ja"
    assert validate_language_code("zh") == "zh"
    assert validate_language_code("ko") == "ko"
    # 프리셋에 없는 언어도 ISO 639-1이면 확장 허용
    assert validate_language_code("fr") == "fr"
    assert validate_language_code("es") == "es"
    assert DEFAULT_SOURCE_LANGUAGE_PRESETS == ("en", "ko", "ja", "zh", "fr", "es", "de")
    assert DEFAULT_TARGET_LANGUAGE_PRESETS == ("ko", "en", "zh", "ja", "fr", "es", "de")
    assert DEFAULT_TARGET_LANGUAGE == "ko"


def test_validate_language_code_rejects_invalid_values() -> None:
    with pytest.raises(ConfigError):
        validate_language_code("")
    with pytest.raises(ConfigError):
        validate_language_code("english")
    with pytest.raises(ConfigError):
        validate_language_code("auto", allow_auto=False)
    with pytest.raises(ConfigError):
        validate_language_code("k1")


def test_config_from_env_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / ".env").write_text(
        "AUDIO2TEXT_LANGUAGE=ja\nAUDIO2TEXT_OPENAI_MODEL=whisper-1\nOPENAI_API_KEY=from_env\n",
        encoding="utf-8",
    )
    (tmp_path / ".env.local").write_text(
        "AUDIO2TEXT_OPENAI_MODEL=gpt-transcribe\nOPENAI_API_KEY=from_env_local\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("AUDIO2TEXT_OPENAI_MODEL", raising=False)
    monkeypatch.delenv("AUDIO2TEXT_LANGUAGE", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    env = load_env_values(tmp_path)
    assert env["AUDIO2TEXT_OPENAI_MODEL"] == "gpt-transcribe"
    assert env["AUDIO2TEXT_LANGUAGE"] == "ja"
    assert env["OPENAI_API_KEY"] == "from_env_local"

    config = TranscribeConfig.from_env(tmp_path)
    assert config.openai_model == "gpt-transcribe"
    assert config.language == "ja"
    assert config.openai_api_key == "from_env_local"
    assert "from_env_local" not in repr(config)

    # OS environment variables must take precedence over .env.local
    monkeypatch.setenv("AUDIO2TEXT_OPENAI_MODEL", "gpt-live-transcribe")
    config_env_override = TranscribeConfig.from_env(tmp_path)
    assert config_env_override.openai_model == "gpt-live-transcribe"


def test_config_validation_errors() -> None:
    with pytest.raises(ConfigError):
        TranscribeConfig(openai_model="   ")
    with pytest.raises(ConfigError):
        TranscribeConfig(chunk_duration_seconds=0)
    with pytest.raises(ConfigError):
        TranscribeConfig(openai_timeout=-1)


def test_models_roundtrip_and_validation() -> None:
    seg = TranscriptSegment(
        start=1.25,
        end=3.5,
        text="  Hello meeting  ",
        language="en",
        speaker="me",
        confidence=0.95,
    )
    assert seg.text == "Hello meeting"
    shifted = seg.shifted(10.0)
    assert shifted.start == 11.25
    assert shifted.end == 13.5
    assert shifted.speaker == "me"

    result = TranscriptResult(
        text="",
        segments=[seg],
        language="en",
        language_probability=0.99,
        duration=4.0,
        provider="local:faster-whisper",
        model="small",
        source_path="sample.wav",
    )
    assert result.text == "Hello meeting"
    restored = TranscriptResult.from_dict(result.to_dict())
    assert restored == result

    info = AudioInfo(path="a.wav", duration=5.0, sample_rate=16000, channels=1, size_bytes=1024)
    assert AudioInfo.from_dict(info.to_dict()) == info

    chunk = AudioChunk(index=0, start_offset=0.0, end_offset=5.0, audio_path="c.wav", size_bytes=512)
    assert chunk.duration == 5.0

    with pytest.raises(ValueError):
        TranscriptSegment(start=3.0, end=1.0, text="bad")
    with pytest.raises(ValueError):
        AudioInfo(path=None, duration=-1.0, sample_rate=16000, channels=1, size_bytes=0)
