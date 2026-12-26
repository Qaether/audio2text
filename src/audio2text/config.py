"""Environment loading, ISO 639-1 language validation, and OpenAI STT configuration.

Languages are never restricted to a hardcoded list: any valid 2-letter ISO 639-1
code is accepted, while recommended source and target presets are exposed as constants.
"""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values

from audio2text.exceptions import ConfigError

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


def validate_language_code(language: str, *, allow_auto: bool = True) -> str:
    """Normalize and validate an ISO 639-1 language code (or 'auto')."""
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


def get_default_data_dir() -> Path:
    """Return the default directory for .env.local, settings, and history.

    Uses the OS user-config directory when running as a packaged executable
    (``sys.frozen``), and ``Path.cwd()`` in normal source/development runs.
    """
    if getattr(sys, "frozen", False):
        if sys.platform == "win32":
            base = Path(os.environ.get("APPDATA") or Path.home())
        elif sys.platform == "darwin":
            base = Path.home() / "Library" / "Application Support"
        else:
            base = Path(os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config"))
        return base / "audio2text"
    return Path.cwd()


def mask_api_key(api_key: str | None) -> str | None:
    """Return a non-sensitive masked hint for UI display (never the raw key)."""
    cleaned = (api_key or "").strip()
    if not cleaned:
        return None
    if len(cleaned) <= 8:
        return "••••"
    return f"{cleaned[:4]}••••{cleaned[-4:]}"


def _resolve_env_local_path(env_dir: str | Path | None = None) -> Path:
    base_dir = Path(env_dir) if env_dir is not None else get_default_data_dir()
    return base_dir / ".env.local"


def save_env_local_secret(
    key: str,
    value: str,
    *,
    env_dir: str | Path | None = None,
) -> Path:
    """Atomically write or update a single secret key in `.env.local` while preserving other lines."""
    clean_key = (key or "").strip()
    if not clean_key or not re.match(r"^[A-Z0-9_]+$", clean_key):
        raise ConfigError(f"Invalid environment variable name: '{key}'")
    clean_val = (value or "").strip()
    if not clean_val:
        raise ConfigError(f"{clean_key} cannot be empty.")
    if "\n" in clean_val or "\r" in clean_val:
        raise ConfigError(f"{clean_key} must be a single line without line breaks.")

    env_path = _resolve_env_local_path(env_dir)
    try:
        env_path.parent.mkdir(parents=True, exist_ok=True)
        existing_lines = (
            env_path.read_text(encoding="utf-8").splitlines()
            if env_path.is_file()
            else []
        )
    except OSError as exc:
        raise ConfigError(f"Failed to read {env_path}: {exc}") from exc

    key_re = re.compile(rf"^\s*(?:export\s+)?{re.escape(clean_key)}\s*=")
    new_line = f"{clean_key}={clean_val}"
    updated_lines: list[str] = []
    replaced = False
    for line in existing_lines:
        if key_re.match(line):
            if not replaced:
                updated_lines.append(new_line)
                replaced = True
            continue
        updated_lines.append(line)
    if not replaced:
        updated_lines.append(new_line)

    tmp_path = env_path.with_suffix(".local.tmp")
    try:
        tmp_path.write_text("\n".join(updated_lines) + "\n", encoding="utf-8")
        tmp_path.replace(env_path)
    except OSError as exc:
        raise ConfigError(f"Failed to save {env_path}: {exc}") from exc
    return env_path


def remove_env_local_secret(
    key: str,
    *,
    env_dir: str | Path | None = None,
) -> bool:
    """Remove a single secret key from `.env.local` if present."""
    clean_key = (key or "").strip()
    if not clean_key or not re.match(r"^[A-Z0-9_]+$", clean_key):
        raise ConfigError(f"Invalid environment variable name: '{key}'")

    env_path = _resolve_env_local_path(env_dir)
    if not env_path.is_file():
        return False

    try:
        existing_lines = env_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ConfigError(f"Failed to read {env_path}: {exc}") from exc

    key_re = re.compile(rf"^\s*(?:export\s+)?{re.escape(clean_key)}\s*=")
    kept = [line for line in existing_lines if not key_re.match(line)]
    if len(kept) == len(existing_lines):
        return False

    tmp_path = env_path.with_suffix(".local.tmp")
    try:
        content = ("\n".join(kept) + "\n") if kept else ""
        tmp_path.write_text(content, encoding="utf-8")
        tmp_path.replace(env_path)
    except OSError as exc:
        raise ConfigError(f"Failed to update {env_path}: {exc}") from exc
    return True


def load_env_values(env_dir: str | Path | None = None) -> dict[str, str]:
    """Load values from `.env`, `.env.local`, and OS environment by precedence.

    Precedence (highest -> lowest):
    1. OS environment variables (`os.environ`)
    2. `.env.local`
    3. `.env`
    """
    base_dir = Path(env_dir) if env_dir is not None else get_default_data_dir()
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
    """OpenAI STT runtime configuration."""

    language: str = "auto"
    target_language: str = DEFAULT_TARGET_LANGUAGE
    openai_model: str = "gpt-transcribe"
    openai_api_key: str | None = field(default=None, repr=False)
    openai_timeout: float = 120.0
    chunk_duration_seconds: float = 600.0
    max_upload_bytes: int = 24 * 1024 * 1024
    prompt: str | None = None

    def __post_init__(self) -> None:
        self.language = validate_language_code(self.language, allow_auto=True)
        self.target_language = validate_language_code(self.target_language, allow_auto=False)

        if not self.openai_model.strip():
            raise ConfigError("OpenAI model name cannot be empty.")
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

        kwargs: dict[str, object] = {
            "language": _get("AUDIO2TEXT_LANGUAGE", "auto"),
            "target_language": _get("AUDIO2TEXT_TARGET_LANGUAGE", DEFAULT_TARGET_LANGUAGE),
            "openai_model": _get("AUDIO2TEXT_OPENAI_MODEL", "gpt-transcribe"),
            "openai_api_key": env.get("OPENAI_API_KEY", "").strip() or None,
            "openai_timeout": _get_float("AUDIO2TEXT_OPENAI_TIMEOUT", 120.0),
            "chunk_duration_seconds": _get_float("AUDIO2TEXT_CHUNK_SECONDS", 600.0),
        }
        kwargs.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**kwargs)  # type: ignore[arg-type]
