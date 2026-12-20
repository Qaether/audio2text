"""환경변수 로딩, 언어 코드 검증 및 STT 설정 모듈.

언어 목록을 코드에 하드코딩하지 않고 모든 ISO 639-1 2자리 언어 코드를 허용하며,
기본 프리셋(입력: en/ja/zh, 타겟: ko)만 편의 상수로 제공합니다.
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

# 초기 기본 프리셋 (확장성을 위해 검증 시 제한 목록으로 사용하지 않음)
DEFAULT_SOURCE_LANGUAGE_PRESETS: tuple[str, ...] = ("en", "ja", "zh")
DEFAULT_TARGET_LANGUAGE: str = "ko"

_ISO_639_1_PATTERN = re.compile(r"^[a-z]{2}$")
_VALID_MODES: frozenset[str] = frozenset({"auto", "local", "openai"})
_VALID_PREFER: frozenset[str] = frozenset({"openai", "local"})


def validate_language_code(language: str, *, allow_auto: bool = True) -> str:
    """ISO 639-1 언어 코드(또는 'auto')를 정규화하고 검증합니다.

    Args:
        language: 언어 코드 (예: "en", "ja", "zh", "ko", "auto").
        allow_auto: "auto"(자동 감지) 허용 여부.

    Returns:
        소문자로 정규화된 언어 코드.

    Raises:
        ConfigError: 언어 코드 형식이 올바르지 않을 때.
    """
    if not isinstance(language, str) or not language.strip():
        raise ConfigError("언어 코드는 비어 있을 수 없습니다.")

    normalized = language.strip().lower()
    if normalized == "auto":
        if allow_auto:
            return "auto"
        raise ConfigError("이 항목에서는 'auto'를 사용할 수 없습니다. ISO 639-1 코드를 지정하세요.")

    if not _ISO_639_1_PATTERN.match(normalized):
        raise ConfigError(
            f"올바르지 않은 ISO 639-1 언어 코드입니다: '{language}'. "
            "2자리 소문자 코드(예: en, ja, zh, ko) 또는 'auto'를 사용하세요."
        )
    return normalized


def load_env_values(env_dir: str | Path | None = None) -> dict[str, str]:
    """`.env`, `.env.local`, 시스템 환경변수를 우선순위에 따라 읽어 반환합니다.

    우선순위 (높음 → 낮음):
    1. 시스템 환경변수 (`os.environ`)
    2. `.env.local`
    3. `.env`

    전역 `os.environ`을 강제로 오염시키지 않고 딕셔너리로 반환해 모듈 독립성을 유지합니다.
    """
    base_dir = Path(env_dir) if env_dir is not None else Path.cwd()
    merged: dict[str, str] = {}

    for filename in (".env", ".env.local"):
        env_path = base_dir / filename
        if env_path.is_file():
            try:
                parsed = dotenv_values(env_path)
            except OSError as exc:
                raise ConfigError(f"환경변수 파일을 읽지 못했습니다: {env_path}") from exc
            for key, value in parsed.items():
                if value is not None:
                    merged[key] = value

    for key, value in os.environ.items():
        merged[key] = value

    return merged


@dataclass(slots=True)
class TranscribeConfig:
    """Phase 1 STT 실행 설정."""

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
                f"지원하지 않는 실행 모드입니다: '{self.mode}'. "
                f"허용 값: {sorted(_VALID_MODES)}"
            )
        if self.prefer not in _VALID_PREFER:
            raise ConfigError(
                f"지원하지 않는 우선 프로바이더입니다: '{self.prefer}'. "
                f"허용 값: {sorted(_VALID_PREFER)}"
            )

        self.language = validate_language_code(self.language, allow_auto=True)
        self.target_language = validate_language_code(self.target_language, allow_auto=False)

        if not self.local_model.strip():
            raise ConfigError("로컬 모델 이름은 비어 있을 수 없습니다.")
        if not self.openai_model.strip():
            raise ConfigError("OpenAI 모델 이름은 비어 있을 수 없습니다.")
        if self.beam_size < 1:
            raise ConfigError(f"beam_size는 1 이상이어야 합니다: {self.beam_size}")
        if self.openai_timeout <= 0:
            raise ConfigError(f"openai_timeout은 양수여야 합니다: {self.openai_timeout}")
        if self.chunk_duration_seconds <= 0:
            raise ConfigError(
                f"chunk_duration_seconds는 양수여야 합니다: {self.chunk_duration_seconds}"
            )
        if self.max_upload_bytes <= 0:
            raise ConfigError(f"max_upload_bytes는 양수여야 합니다: {self.max_upload_bytes}")

        if self.openai_api_key is not None and not self.openai_api_key.strip():
            self.openai_api_key = None

    @classmethod
    def from_env(
        cls,
        env_dir: str | Path | None = None,
        **overrides: object,
    ) -> TranscribeConfig:
        """`.env`, `.env.local`, 시스템 환경변수로부터 설정 객체를 생성합니다."""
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
                raise ConfigError(f"환경변수 {key}는 숫자여야 합니다: '{raw}'") from exc

        def _get_int(key: str, default: int) -> int:
            raw = env.get(key, "").strip()
            if not raw:
                return default
            try:
                return int(raw)
            except ValueError as exc:
                raise ConfigError(f"환경변수 {key}는 정수여야 합니다: '{raw}'") from exc

        def _get_bool(key: str, default: bool) -> bool:
            raw = env.get(key, "").strip().lower()
            if not raw:
                return default
            if raw in {"1", "true", "yes", "on"}:
                return True
            if raw in {"0", "false", "no", "off"}:
                return False
            raise ConfigError(f"환경변수 {key}는 불리언(true/false)이어야 합니다: '{raw}'")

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
