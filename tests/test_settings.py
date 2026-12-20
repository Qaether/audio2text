"""독립 SettingsStore 및 AppSettings 단위 테스트."""

from __future__ import annotations

from pathlib import Path

import pytest

from audio2text.exceptions import ConfigError
from audio2text.settings_store import (
    AppSettings,
    SettingsStore,
    discover_openai_models,
    get_model_presets,
)


def test_settings_store_load_update_and_reset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in (
        "AUDIO2TEXT_MODE",
        "AUDIO2TEXT_OPENAI_MODEL",
        "AUDIO2TEXT_OPENAI_TRANSLATE_MODEL",
        "AUDIO2TEXT_OPENAI_SUMMARY_MODEL",
        "AUDIO2TEXT_LOCAL_MODEL",
    ):
        monkeypatch.delenv(var, raising=False)

    store = SettingsStore(storage_path=tmp_path / "settings.json", env_dir=tmp_path)
    initial = store.load()
    assert initial.openai_stt_model == "gpt-transcribe"
    assert initial.openai_translate_model == "gpt-6-luna"
    assert initial.openai_summary_model == "gpt-6.1-terra"
    assert initial.vad_silence_seconds == 0.45
    assert initial.vad_max_utterance_seconds == 6.0

    updated = store.update(
        {
            "openai_translate_model": "gpt-5.4-mini",
            "openai_summary_model": "gpt-5.4",
            "local_stt_model": "large-v3-turbo",
            "vad_silence_seconds": 0.35,
            "vad_max_utterance_seconds": 5.0,
        }
    )
    assert store.path.is_file()
    assert updated.openai_translate_model == "gpt-5.4-mini"
    assert updated.openai_summary_model == "gpt-5.4"
    assert updated.local_stt_model == "large-v3-turbo"
    assert store.load().openai_summary_model == "gpt-5.4"

    # API 키 등 민감 정보는 설정 JSON에 절대 저장되지 않아야 함
    raw_json = store.path.read_text(encoding="utf-8")
    assert "api_key" not in raw_json.lower()

    reset = store.reset()
    assert not store.path.is_file()
    assert reset.openai_translate_model == "gpt-6-luna"
    assert reset.openai_summary_model == "gpt-6.1-terra"


def test_app_settings_validation_and_presets() -> None:
    with pytest.raises(ConfigError):
        AppSettings(openai_stt_model="   ")
    with pytest.raises(ConfigError):
        AppSettings(ollama_base_url="ftp://invalid")
    with pytest.raises(ConfigError):
        AppSettings(vad_silence_seconds=0.05)
    with pytest.raises(ConfigError):
        AppSettings(vad_max_utterance_seconds=60.0)

    presets = get_model_presets(ollama_base_url=None)
    assert "gpt-transcribe" in presets["openai_stt"]
    assert "gpt-6-luna" in presets["openai_translate"]
    assert "gpt-6.1-terra" in presets["openai_summary"]
    assert len(presets["openai_translate"]) >= 10
    assert "small" in presets["local_stt"]
    assert presets["target_languages"] == ["ko", "en", "zh", "ja", "fr", "es", "de"]
    for lang in ("ko", "en", "zh", "ja", "fr", "es", "de"):
        assert AppSettings(target_language=lang).target_language == lang


def test_discover_openai_models_filters_and_sorts() -> None:
    class _FakeResp:
        status_code = 200

        def json(self) -> dict[str, object]:
            return {
                "data": [
                    {"id": "gpt-4o-mini"},
                    {"id": "gpt-5.4-nano"},
                    {"id": "gpt-5.4-mini"},
                    {"id": "gpt-5.4"},
                    {"id": "gpt-transcribe"},
                    {"id": "whisper-1"},
                    {"id": "text-embedding-3-small"},
                    {"id": "tts-1"},
                ]
            }

    class _FakeClient:
        def get(self, url: str, headers: dict[str, str]) -> _FakeResp:
            assert url.endswith("/v1/models")
            assert headers["Authorization"] == "Bearer test-key"
            return _FakeResp()

    discovered = discover_openai_models("test-key", http_client=_FakeClient())
    assert "gpt-transcribe" in discovered["stt"]
    assert "whisper-1" in discovered["stt"]
    assert discovered["stt"][0] == "gpt-transcribe"
    assert discovered["chat"][:3] == ["gpt-5.4", "gpt-5.4-mini", "gpt-5.4-nano"]
    assert "text-embedding-3-small" not in discovered["chat"]
    assert "tts-1" not in discovered["chat"]
