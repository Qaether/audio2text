"""Environment loading, ISO 639-1 language validation, and STT configuration.

Languages are never restricted to a hardcoded list: any valid 2-letter ISO 639-1
code is accepted, while recommended source and target presets are exposed as constants.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from dotenv import dotenv_values

from audio2text.exceptions import ConfigError

ProviderMode = Literal["auto", "local", "openai"]
PreferProvider = Literal["openai", "local"]

# Recommended language presets (validation accepts any ISO 639-1 2-letter code)
DEFAULT_SOURCE_LANGUAGE_PRESETS: tuple[str, ...] = ("en", "ko", "ja", "zh", "fr", "es", "de")
DEFAULT_TARGET_LANGUAGE_PRESETS: tuple[str, ...] = ("ko", "en", "zh", "ja", "fr", "es", "de")
DEFAULT_TARGET_LANGUAGE: str = "ko"

LANGUAGE_LABELS: dict[str, str] = {
    "auto": "Auto-detect",
    "ko": "Korean (ko)",
    "en": "English (en)",
    "zh": "Chinese (zh)",
    "ja": "Japanese (ja)",
    "fr": "French (fr)",
    "es": "Spanish (es)",
    "de": "German (de)",
}

_ISO_639_1_PATTERN = re.compile(r"^[a-z]{2}$")
_VALID_MODES: frozenset[str] = frozenset({"auto", "local", "openai"})
_VALID_PREFER: frozenset[str] = frozenset({"openai", "local"})


def validate_language_code(language: str, *, allow_auto: bool = True) -> str:
    """Normalize and validate an ISO 639-1 language code (or 'auto').

    Args:
        language: Language code (e.g., "en", "ko", "zh", "ja", "fr", "es", "de", "auto").
        allow_auto: Whether to allow "auto" (automatic language detection).

    Returns:
        Normalized lowercase language code.

    Raises:
        ConfigError: If the language code format is invalid.
    """
    if not isinstance(language, str) or not language.strip():
        raise ConfigError("Language code cannot be empty.")

    normalized = language.strip().lower()
    if normalized == "auto":
        if allow_auto:
            return "auto"
        raise ConfigError("'auto' is not allowed here. Specify an ISO 639-1 code (e.g., ko, en, zh, ja, fr, es, de).")

    if not _ISO_639_1_PATTERN.match(normalized):
        raise ConfigError(
            f"Invalid ISO 639-1 language code: '{language}'. "
            "Use a 2-letter lowercase code (e.g., en, ko, zh, ja, fr, es, de) or 'auto'."
        )
    return normalized


def load_env_values(env_dir: str | Path | None = None) -> dict[str, str]:
    """Load values from `.env`, `.env.local`, and OS environment by precedence.

    Precedence (highest -> lowest):
    1. OS environment variables (`os.environ`)
    2. `.env.local`
    3. `.env`

    Returns a dictionary without mutating global `os.environ` to keep modules isolated.
    """
    base_dir = Path(env_dir) if env_dir is not None else Path.cwd()
    merged: dict[str, str] = {}

    for filename in (".env", ".env.local"):
        env_path = base_dir / filename
        if env_path.is_file():
            try:
                parsed = dotenv_values(env_path)
            except OSError as exc:
                raise ConfigError(f"Failed to read environment file: {env_path}") from exc
            for key, value in parsed.items():
                if value is not None:
                    merged[key] = value

    for key, value in os.environ.items():
        merged[key] = value

    return merged


@dataclass(slots=True)
class TranscribeConfig:
    """Phase 1 STT runtime configuration."""

    mode: ProviderMode = "auto"
    prefer: PreferProvider = "openai"
    language: str = "auto"
    target_language: str = DEFAULT_TARGET_LANGUAGE
    local_model: str = "small"
    local_device: str = "auto"
    local_compute_type: str = "auto"
    vad_filter: bool = True
    beam_size: int = 5
    openai_model: str = "gpt-transcribe"
    openai_api_key: str | None = field(default=None, repr=False)
    openai_timeout: float = 120.0
    chunk_duration_seconds: float = 600.0
    max_upload_bytes: int = 24 * 1024 * 1024
    prompt: str | None = None

    def __post_init__(self) -> None:
        if self.mode not in _VALID_MODES:
            raise ConfigError(
                f"Unsupported execution mode: '{self.mode}'. Allowed: {sorted(_VALID_MODES)}"
            )
        if self.prefer not in _VALID_PREFER:
            raise ConfigError(
                f"Unsupported preferred provider: '{self.prefer}'. Allowed: {sorted(_VALID_PREFER)}"
            )

        self.language = validate_language_code(self.language, allow_auto=True)
        self.target_language = validate_language_code(self.target_language, allow_auto=False)

        if not self.local_model.strip():
            raise ConfigError("Local model name cannot be empty.")
        if not self.openai_model.strip():
            raise ConfigError("OpenAI model name cannot be empty.")
        if self.beam_size < 1:
            raise ConfigError(f"beam_size must be at least 1: {self.beam_size}")
        if self.openai_timeout <= 0:
            raise ConfigError(f"openai_timeout must be positive: {self.openai_timeout}")
        if self.chunk_duration_seconds <= 0:
            raise ConfigError(
                f"chunk_duration_seconds must be positive: {self.chunk_duration_seconds}"
            )
        if self.max_upload_bytes <= 0:
            raise ConfigError(f"max_upload_bytes must be positive: {self.max_upload_bytes}")

        if self.openai_api_key is not None and not self.openai_api_key.strip():
            self.openai_api_key = None

    @classmethod
    def from_env(
        cls,
        env_dir: str | Path | None = None,
        **overrides: object,
    ) -> TranscribeConfig:
        """Create configuration from `.env`, `.env.local`, and OS environment variables."""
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

        def _get_int(key: str, default: int) -> int:
            raw = env.get(key, "").strip()
            if not raw:
                return default
            try:
                return int(raw)
            except ValueError as exc:
                raise ConfigError(f"Environment variable {key} must be an integer: '{raw}'") from exc

        def _get_bool(key: str, default: bool) -> bool:
            raw = env.get(key, "").strip().lower()
            if not raw:
                return default
            if raw in {"1", "true", "yes", "on"}:
                return True
            if raw in {"0", "false", "no", "off"}:
                return False
            raise ConfigError(f"Environment variable {key} must be boolean (true/false): '{raw}'")

        kwargs: dict[str, object] = {
            "mode": _get("AUDIO2TEXT_MODE", "auto"),
            "prefer": _get("AUDIO2TEXT_PREFER", "openai"),
            "language": _get("AUDIO2TEXT_LANGUAGE", "auto"),
            "target_language": _get("AUDIO2TEXT_TARGET_LANGUAGE", DEFAULT_TARGET_LANGUAGE),
            "local_model": _get("AUDIO2TEXT_LOCAL_MODEL", "small"),
            "local_device": _get("AUDIO2TEXT_LOCAL_DEVICE", "auto"),
            "local_compute_type": _get("AUDIO2TEXT_LOCAL_COMPUTE_TYPE", "auto"),
            "vad_filter": _get_bool("AUDIO2TEXT_VAD_FILTER", True),
            "beam_size": _get_int("AUDIO2TEXT_BEAM_SIZE", 5),
            "openai_model": _get("AUDIO2TEXT_OPENAI_MODEL", "gpt-transcribe"),
            "openai_api_key": env.get("OPENAI_API_KEY", "").strip() or None,
            "openai_timeout": _get_float("AUDIO2TEXT_OPENAI_TIMEOUT", 120.0),
            "chunk_duration_seconds": _get_float("AUDIO2TEXT_CHUNK_SECONDS", 600.0),
        }
        kwargs.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**kwargs)  # type: ignore[arg-type]
