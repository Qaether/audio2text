"""Standalone runtime settings persistence, validation, and model discovery module.

Never stores or exposes secrets (such as API keys). Persists only non-sensitive
runtime preferences (selected models, languages, execution mode, VAD tuning) to a
local JSON file and can be imported and reused independently.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from audio2text.config import (
    DEFAULT_SOURCE_LANGUAGE_PRESETS,
    DEFAULT_TARGET_LANGUAGE,
    DEFAULT_TARGET_LANGUAGE_PRESETS,
    LANGUAGE_LABELS,
    PreferProvider,
    ProviderMode,
    TranscribeConfig,
    load_env_values,
    validate_language_code,
)
from audio2text.exceptions import ConfigError

# Recommended presets (merged with live OpenAI / Ollama models when available)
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
LOCAL_STT_MODEL_PRESETS: tuple[str, ...] = (
    "tiny",
    "base",
    "small",
    "medium",
    "large-v3-turbo",
    "large-v3",
)
OLLAMA_MODEL_PRESETS: tuple[str, ...] = (
    "qwen2.5:7b",
    "qwen2.5:3b",
    "gemma3:4b",
    "llama3.2:3b",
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

_VALID_MODES: frozenset[str] = frozenset({"auto", "local", "openai"})
_VALID_PREFER: frozenset[str] = frozenset({"openai", "local"})
_DEFAULT_SETTINGS_FILENAME = ".audio2text_settings.json"


def _validate_non_empty(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{field_name} cannot be empty.")
    return value.strip()


def _validate_http_url(url: str, field_name: str) -> str:
    cleaned = _validate_non_empty(url, field_name).rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ConfigError(f"{field_name} must be a valid http/https URL: '{url}'")
    return cleaned


@dataclass(slots=True)
class AppSettings:
    """Non-sensitive runtime model and execution preferences shared across UI and pipelines."""

    mode: ProviderMode = "auto"
    prefer: PreferProvider = "openai"
    source_language: str = "auto"
    target_language: str = DEFAULT_TARGET_LANGUAGE
    openai_stt_model: str = "gpt-transcribe"
    openai_translate_model: str = "gpt-6-luna"
    openai_summary_model: str = "gpt-6.1-terra"
    local_stt_model: str = "small"
    local_device: str = "auto"
    local_compute_type: str = "auto"
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5:7b"
    vad_silence_seconds: float = 0.45
    vad_max_utterance_seconds: float = 6.0

    def __post_init__(self) -> None:
        if self.mode not in _VALID_MODES:
            raise ConfigError(f"Unsupported execution mode: '{self.mode}'")
        if self.prefer not in _VALID_PREFER:
            raise ConfigError(f"Unsupported preferred provider: '{self.prefer}'")

        self.source_language = validate_language_code(self.source_language, allow_auto=True)
        self.target_language = validate_language_code(self.target_language, allow_auto=False)
        self.openai_stt_model = _validate_non_empty(self.openai_stt_model, "OpenAI STT model")
        self.openai_translate_model = _validate_non_empty(
            self.openai_translate_model, "OpenAI translation model"
        )
        self.openai_summary_model = _validate_non_empty(
            self.openai_summary_model, "OpenAI meeting notes model"
        )
        self.local_stt_model = _validate_non_empty(self.local_stt_model, "Local STT model")
        self.local_device = _validate_non_empty(self.local_device, "Local device")
        self.local_compute_type = _validate_non_empty(self.local_compute_type, "Local compute type")
        self.ollama_base_url = _validate_http_url(self.ollama_base_url, "Ollama server URL")
        self.ollama_model = _validate_non_empty(self.ollama_model, "Ollama model")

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
            "mode": self.mode,
            "prefer": self.prefer,
            "source_language": self.source_language,
            "target_language": self.target_language,
            "openai_stt_model": self.openai_stt_model,
            "openai_translate_model": self.openai_translate_model,
            "openai_summary_model": self.openai_summary_model,
            "local_stt_model": self.local_stt_model,
            "local_device": self.local_device,
            "local_compute_type": self.local_compute_type,
            "ollama_base_url": self.ollama_base_url,
            "ollama_model": self.ollama_model,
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
            mode=_get("AUDIO2TEXT_MODE", "auto"),  # type: ignore[arg-type]
            prefer=_get("AUDIO2TEXT_PREFER", "openai"),  # type: ignore[arg-type]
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
            local_stt_model=_get("AUDIO2TEXT_LOCAL_MODEL", "small"),
            local_device=_get("AUDIO2TEXT_LOCAL_DEVICE", "auto"),
            local_compute_type=_get("AUDIO2TEXT_LOCAL_COMPUTE_TYPE", "auto"),
            ollama_base_url=_get("AUDIO2TEXT_OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
            ollama_model=_get("AUDIO2TEXT_OLLAMA_MODEL", "qwen2.5:7b"),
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
            "mode": self.mode,
            "prefer": self.prefer,
            "language": self.source_language,
            "target_language": self.target_language,
            "local_model": self.local_stt_model,
            "local_device": self.local_device,
            "local_compute_type": self.local_compute_type,
            "openai_model": self.openai_stt_model,
        }
        base_kwargs.update({k: v for k, v in overrides.items() if v is not None})
        return TranscribeConfig.from_env(env_dir=env_dir, **base_kwargs)


def discover_ollama_models(base_url: str, *, timeout: float = 1.5) -> list[str]:
    """Query locally installed Ollama models safely (returns empty list if unreachable)."""
    try:
        cleaned = _validate_http_url(base_url, "Ollama server URL")
        with httpx.Client(timeout=timeout) as client:
            resp = client.get(f"{cleaned}/api/tags")
            if resp.status_code != 200:
                return []
            data = resp.json()
            models = data.get("models", []) if isinstance(data, dict) else []
            names = [str(item.get("name", "")).strip() for item in models if isinstance(item, dict)]
            return [name for name in names if name]
    except Exception:
        return []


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
    ollama_base_url: str | None = None,
    *,
    openai_api_key: str | None = None,
    probe_openai: bool = False,
) -> dict[str, Any]:
    """Return recommended model & language presets plus live OpenAI/Ollama discovery results."""
    installed_ollama = discover_ollama_models(ollama_base_url) if ollama_base_url else []
    merged_ollama: list[str] = list(installed_ollama)
    for preset in OLLAMA_MODEL_PRESETS:
        if preset not in merged_ollama:
            merged_ollama.append(preset)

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
        "local_stt": list(LOCAL_STT_MODEL_PRESETS),
        "ollama": merged_ollama,
        "ollama_installed": installed_ollama,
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
        self._env_dir = Path(env_dir) if env_dir is not None else Path.cwd()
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
