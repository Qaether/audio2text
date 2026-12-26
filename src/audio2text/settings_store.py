"""Standalone runtime settings persistence, validation, and OpenAI model discovery module.

Never stores or exposes secrets (such as API keys). Persists only non-sensitive
runtime preferences (selected OpenAI models, languages, VAD tuning) to a local JSON file.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from audio2text.config import (
    DEFAULT_SOURCE_LANGUAGE_PRESETS,
    DEFAULT_TARGET_LANGUAGE,
    DEFAULT_TARGET_LANGUAGE_PRESETS,
    LANGUAGE_LABELS,
    TranscribeConfig,
    get_default_data_dir,
    load_env_values,
    validate_language_code,
)
from audio2text.exceptions import ConfigError

# Recommended OpenAI presets (merged with live /v1/models when available)
OPENAI_STT_MODEL_PRESETS: tuple[str, ...] = (
    "gpt-transcribe",
    "gpt-live-transcribe",
    "gpt-4o-transcribe",
    "gpt-4o-mini-transcribe",
    "whisper-1",
)
OPENAI_TRANSLATE_MODEL_PRESETS: tuple[str, ...] = (
    "gpt-6-luna",
    "gpt-6.1-terra",
    "gpt-6.2-sol",
    "gpt-6.3-astra",
    "gpt-5.4-nano",
    "gpt-5.4-mini",
    "gpt-5.4",
    "gpt-5.2",
    "gpt-5.1",
    "gpt-4.1-nano",
    "gpt-4.1-mini",
    "gpt-4o-mini",
)
OPENAI_SUMMARY_MODEL_PRESETS: tuple[str, ...] = (
    "gpt-6.1-terra",
    "gpt-6-luna",
    "gpt-6.2-sol",
    "gpt-6.3-astra",
    "gpt-5.4-mini",
    "gpt-5.4",
    "gpt-5.4-pro",
    "gpt-5.4-nano",
    "gpt-5.2",
    "gpt-5.1",
    "gpt-4.1",
    "gpt-4o",
)

_CHAT_EXCLUDE_KEYWORDS: tuple[str, ...] = (
    "transcribe",
    "whisper",
    "tts",
    "audio",
    "realtime",
    "image",
    "dall-e",
    "embedding",
    "moderation",
    "sora",
    "search-preview",
)

_DEFAULT_SETTINGS_FILENAME = ".audio2text_settings.json"


def _validate_non_empty(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{field_name} cannot be empty.")
    return value.strip()


@dataclass(slots=True)
class AppSettings:
    """Non-sensitive runtime OpenAI model and language preferences shared across UI and pipelines."""

    source_language: str = "auto"
    target_language: str = DEFAULT_TARGET_LANGUAGE
    openai_stt_model: str = "gpt-transcribe"
    openai_translate_model: str = "gpt-6-luna"
    openai_summary_model: str = "gpt-6.1-terra"
    vad_silence_seconds: float = 0.45
    vad_max_utterance_seconds: float = 6.0

    def __post_init__(self) -> None:
        self.source_language = validate_language_code(self.source_language, allow_auto=True)
        self.target_language = validate_language_code(self.target_language, allow_auto=False)
        self.openai_stt_model = _validate_non_empty(self.openai_stt_model, "OpenAI STT model")
        self.openai_translate_model = _validate_non_empty(
            self.openai_translate_model, "OpenAI translation model"
        )
        self.openai_summary_model = _validate_non_empty(
            self.openai_summary_model, "OpenAI meeting notes model"
        )

        self.vad_silence_seconds = float(self.vad_silence_seconds)
        self.vad_max_utterance_seconds = float(self.vad_max_utterance_seconds)
        if not (0.2 <= self.vad_silence_seconds <= 5.0):
            raise ConfigError(
                f"vad_silence_seconds must be between 0.2 and 5.0 seconds: {self.vad_silence_seconds}"
            )
        if not (2.0 <= self.vad_max_utterance_seconds <= 30.0):
            raise ConfigError(
                f"vad_max_utterance_seconds must be between 2.0 and 30.0 seconds: {self.vad_max_utterance_seconds}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_language": self.source_language,
            "target_language": self.target_language,
            "openai_stt_model": self.openai_stt_model,
            "openai_translate_model": self.openai_translate_model,
            "openai_summary_model": self.openai_summary_model,
            "vad_silence_seconds": self.vad_silence_seconds,
            "vad_max_utterance_seconds": self.vad_max_utterance_seconds,
        }

    @classmethod
    def from_env(cls, env_dir: str | Path | None = None) -> AppSettings:
        """Build default settings from `.env`, `.env.local`, and OS environment."""
        env = load_env_values(env_dir)

        def _get(key: str, default: str) -> str:
            val = env.get(key, "").strip()
            return val if val else default

        def _get_float(key: str, default: float) -> float:
            raw = env.get(key, "").strip()
            if not raw:
                return default
            try:
                return float(raw)
            except ValueError as exc:
                raise ConfigError(f"Environment variable {key} must be a number: '{raw}'") from exc

        chat_fallback = _get("AUDIO2TEXT_OPENAI_CHAT_MODEL", "")
        return cls(
            source_language=_get("AUDIO2TEXT_LANGUAGE", "auto"),
            target_language=_get("AUDIO2TEXT_TARGET_LANGUAGE", DEFAULT_TARGET_LANGUAGE),
            openai_stt_model=_get("AUDIO2TEXT_OPENAI_MODEL", "gpt-transcribe"),
            openai_translate_model=_get(
                "AUDIO2TEXT_OPENAI_TRANSLATE_MODEL",
                chat_fallback or "gpt-6-luna",
            ),
            openai_summary_model=_get(
                "AUDIO2TEXT_OPENAI_SUMMARY_MODEL",
                chat_fallback or "gpt-6.1-terra",
            ),
            vad_silence_seconds=_get_float("AUDIO2TEXT_VAD_SILENCE_SECONDS", 0.45),
            vad_max_utterance_seconds=_get_float("AUDIO2TEXT_VAD_MAX_UTTERANCE_SECONDS", 6.0),
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, base: AppSettings | None = None) -> AppSettings:
        """Merge a partial or full dictionary onto base settings and validate."""
        merged = (base or cls()).to_dict()
        allowed_keys = set(merged.keys())
        for key, value in data.items():
            if key in allowed_keys and value is not None:
                merged[key] = value
        return cls(**merged)

    def to_transcribe_config(
        self,
        *,
        env_dir: str | Path | None = None,
        **overrides: object,
    ) -> TranscribeConfig:
        """Combine current AppSettings with env-injected secrets into a TranscribeConfig."""
        base_kwargs: dict[str, object] = {
            "language": self.source_language,
            "target_language": self.target_language,
            "openai_model": self.openai_stt_model,
        }
        base_kwargs.update({k: v for k, v in overrides.items() if v is not None})
        return TranscribeConfig.from_env(env_dir=env_dir, **base_kwargs)


def _model_sort_key(model_id: str) -> tuple[int, int, str]:
    """Sort newest model generations and canonical aliases first."""
    lower = model_id.lower()
    if lower.startswith("gpt-6"):
        rank = 0
    elif lower.startswith("gpt-5.4"):
        rank = 1
    elif lower.startswith("gpt-5."):
        rank = 2
    elif lower.startswith("gpt-5"):
        rank = 3
    elif lower.startswith("gpt-transcribe") or lower.startswith("gpt-live-transcribe"):
        rank = 0
    elif lower.startswith("gpt-4.1"):
        rank = 4
    elif lower.startswith("gpt-4o"):
        rank = 5
    elif lower.startswith(("o4", "o3", "o1")):
        rank = 6
    else:
        rank = 9
    is_snapshot = 1 if any(token.isdigit() and len(token) == 4 for token in lower.split("-")) else 0
    return (rank, is_snapshot, lower)


def discover_openai_models(
    api_key: str | None,
    *,
    timeout: float = 3.0,
    http_client: Any | None = None,
) -> dict[str, list[str]]:
    """Fetch available STT and chat LLM models from OpenAI's `/v1/models` endpoint."""
    if not api_key or not api_key.strip():
        return {"stt": [], "chat": []}

    headers = {"Authorization": f"Bearer {api_key.strip()}"}
    try:
        if http_client is not None:
            resp = http_client.get("https://api.openai.com/v1/models", headers=headers)
        else:
            with httpx.Client(timeout=timeout) as client:
                resp = client.get("https://api.openai.com/v1/models", headers=headers)
        if resp.status_code != 200:
            return {"stt": [], "chat": []}
        payload = resp.json()
    except Exception:
        return {"stt": [], "chat": []}

    raw_items = payload.get("data", []) if isinstance(payload, dict) else []
    stt_models: set[str] = set()
    chat_models: set[str] = set()

    for item in raw_items:
        if not isinstance(item, dict):
            continue
        model_id = str(item.get("id", "")).strip()
        if not model_id:
            continue
        lower = model_id.lower()
        if "transcribe" in lower or "whisper" in lower:
            stt_models.add(model_id)
            continue
        if lower.startswith(("gpt-", "o1", "o3", "o4", "chatgpt-")) and not any(
            bad in lower for bad in _CHAT_EXCLUDE_KEYWORDS
        ):
            chat_models.add(model_id)

    return {
        "stt": sorted(stt_models, key=_model_sort_key),
        "chat": sorted(chat_models, key=_model_sort_key),
    }


def get_model_presets(
    *,
    openai_api_key: str | None = None,
    probe_openai: bool = False,
) -> dict[str, Any]:
    """Return recommended OpenAI model & language presets plus live discovery results."""
    live_openai = (
        discover_openai_models(openai_api_key)
        if (probe_openai and openai_api_key)
        else {"stt": [], "chat": []}
    )

    def _merge(presets: tuple[str, ...], live: list[str]) -> list[str]:
        out = list(presets)
        for item in live:
            if item not in out:
                out.append(item)
        return out

    return {
        "openai_stt": _merge(OPENAI_STT_MODEL_PRESETS, live_openai["stt"]),
        "openai_translate": _merge(OPENAI_TRANSLATE_MODEL_PRESETS, live_openai["chat"]),
        "openai_summary": _merge(OPENAI_SUMMARY_MODEL_PRESETS, live_openai["chat"]),
        "openai_stt_live": live_openai["stt"],
        "openai_chat_live": live_openai["chat"],
        "openai_stt_recommended": list(OPENAI_STT_MODEL_PRESETS),
        "openai_translate_recommended": list(OPENAI_TRANSLATE_MODEL_PRESETS),
        "openai_summary_recommended": list(OPENAI_SUMMARY_MODEL_PRESETS),
        "source_languages": ["auto", *DEFAULT_SOURCE_LANGUAGE_PRESETS],
        "target_languages": list(DEFAULT_TARGET_LANGUAGE_PRESETS),
        "language_labels": dict(LANGUAGE_LABELS),
    }


class SettingsStore:
    """Thread-safe local JSON settings store."""

    def __init__(
        self,
        storage_path: str | Path | None = None,
        *,
        env_dir: str | Path | None = None,
    ) -> None:
        self._env_dir = Path(env_dir) if env_dir is not None else get_default_data_dir()
        self._path = (
            Path(storage_path)
            if storage_path is not None
            else self._env_dir / _DEFAULT_SETTINGS_FILENAME
        )
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        return self._path

    def load(self) -> AppSettings:
        """Load environment defaults overlaid with persisted JSON settings."""
        base = AppSettings.from_env(self._env_dir)
        with self._lock:
            if not self._path.is_file():
                return base
            try:
                raw = json.loads(self._path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ConfigError(f"Failed to read settings file ({self._path}): {exc}") from exc
            if not isinstance(raw, dict):
                raise ConfigError(f"Invalid settings file format ({self._path}).")
            return AppSettings.from_dict(raw, base=base)

    def update(self, patch: dict[str, Any]) -> AppSettings:
        """Validate, merge, and persist updated settings."""
        current = self.load()
        updated = AppSettings.from_dict(patch, base=current)
        with self._lock:
            try:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                self._path.write_text(
                    json.dumps(updated.to_dict(), ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
            except OSError as exc:
                raise ConfigError(f"Failed to write settings file ({self._path}): {exc}") from exc
        return updated

    def reset(self) -> AppSettings:
        """Remove persisted user overrides and restore environment defaults."""
        with self._lock:
            if self._path.is_file():
                try:
                    self._path.unlink()
                except OSError as exc:
                    raise ConfigError(f"Failed to reset settings file ({self._path}): {exc}") from exc
        return AppSettings.from_env(self._env_dir)
