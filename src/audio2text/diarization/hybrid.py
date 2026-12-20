"""Hybrid speaker diarization router and factory."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

from audio2text.config import load_env_values
from audio2text.diarization.acoustic import AcousticDiarizer
from audio2text.diarization.base import DiarizerProvider
from audio2text.diarization.models import DiarizationResult
from audio2text.diarization.pyannote_diarizer import DEFAULT_PYANNOTE_MODEL, PyannoteDiarizer
from audio2text.exceptions import (
    ConfigError,
    DiarizationError,
    OfflineFallbackError,
    ProviderError,
)
from audio2text.models import TranscriptSegment

logger = logging.getLogger(__name__)


class HybridDiarizerProvider(DiarizerProvider):
    """Priority-chain speaker diarizer (e.g. pyannote neural -> zero-dependency acoustic)."""

    def __init__(
        self,
        providers: list[DiarizerProvider],
        *,
        on_fallback: Callable[[str, Exception | None], None] | None = None,
    ) -> None:
        if not providers:
            raise ConfigError("At least one diarization provider is required.")
        self._providers = providers
        self._on_fallback = on_fallback

    @property
    def name(self) -> str:
        return "hybrid(" + "->".join(p.name for p in self._providers) + ")"

    @property
    def model_name(self) -> str:
        return "|".join(p.model_name for p in self._providers)

    def is_available(self) -> bool:
        return any(p.is_available() for p in self._providers)

    def _notify_fallback(self, reason: str, exc: Exception | None) -> None:
        if self._on_fallback is not None:
            try:
                self._on_fallback(reason, exc)
            except Exception:
                logger.exception("Diarization fallback notification callback raised an error.")

    def diarize_file(
        self,
        audio_path: str | Path,
        *,
        num_speakers: int | None = None,
        min_speakers: int = 1,
        max_speakers: int = 6,
        segments: list[TranscriptSegment] | None = None,
    ) -> DiarizationResult:
        first_error: Exception | None = None
        last_error: Exception | None = None

        for idx, provider in enumerate(self._providers):
            if not provider.is_available():
                reason = f"Diarization provider ({provider.name}) is unavailable; falling back."
                if idx < len(self._providers) - 1:
                    self._notify_fallback(reason, None)
                continue
            try:
                return provider.diarize_file(
                    audio_path,
                    num_speakers=num_speakers,
                    min_speakers=min_speakers,
                    max_speakers=max_speakers,
                    segments=segments,
                )
            except (ProviderError, DiarizationError) as exc:
                if first_error is None:
                    first_error = exc
                last_error = exc
                logger.warning("Diarizer (%s) failed, trying fallback: %s", provider.name, exc)
                if idx < len(self._providers) - 1:
                    self._notify_fallback(str(exc), exc)

        raise OfflineFallbackError(
            "All configured speaker diarization providers failed.",
            primary_error=first_error,
            fallback_error=last_error,
        ) from last_error


def create_diarizer(
    *,
    mode: str = "auto",
    env_dir: str | Path | None = None,
    hf_token: str | None = None,
    pyannote_model: str | None = None,
    distance_threshold: float = 0.22,
    on_fallback: Callable[[str, Exception | None], None] | None = None,
) -> DiarizerProvider:
    """Create a standalone or hybrid speaker diarizer.

    Supported modes:
    - ``auto``: tries pyannote.audio when installed + HF_TOKEN set, otherwise falls back to AcousticDiarizer.
    - ``acoustic``: pure-NumPy offline acoustic clustering (no extra dependencies).
    - ``pyannote``: neural pyannote.audio only.
    """
    normalized_mode = mode.strip().lower()
    if normalized_mode not in {"auto", "acoustic", "pyannote"}:
        raise ConfigError(
            f"Unsupported diarization mode: '{mode}'. Allowed: auto, acoustic, pyannote."
        )

    env = load_env_values(env_dir)
    token = (
        hf_token
        if hf_token is not None
        else (env.get("HF_TOKEN", "").strip() or env.get("AUDIO2TEXT_HF_TOKEN", "").strip() or None)
    )
    model = (
        pyannote_model
        or env.get("AUDIO2TEXT_PYANNOTE_MODEL", "").strip()
        or DEFAULT_PYANNOTE_MODEL
    )

    acoustic = AcousticDiarizer(distance_threshold=distance_threshold)
    if normalized_mode == "acoustic":
        return acoustic

    pyannote = PyannoteDiarizer(hf_token=token, model=model)
    if normalized_mode == "pyannote":
        return pyannote

    return HybridDiarizerProvider([pyannote, acoustic], on_fallback=on_fallback)
