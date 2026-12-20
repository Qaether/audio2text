"""Optional neural speaker diarization adapter powered by pyannote.audio.

Requires the optional `pyannote.audio` dependency and a Hugging Face token
(`HF_TOKEN` or `AUDIO2TEXT_HF_TOKEN`) provided via `.env.local` / environment.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

from audio2text.diarization.base import DiarizerProvider, _canonicalize_speaker_labels
from audio2text.diarization.models import DiarizationResult, SpeakerTurn
from audio2text.exceptions import DiarizationError, ProviderNotAvailableError
from audio2text.models import TranscriptSegment

DEFAULT_PYANNOTE_MODEL = "pyannote/speaker-diarization-3.1"


class PyannoteDiarizer(DiarizerProvider):
    """High-accuracy neural speaker diarizer using pyannote.audio (optional plugin)."""

    def __init__(
        self,
        *,
        hf_token: str | None = None,
        model: str = DEFAULT_PYANNOTE_MODEL,
        speaker_prefix: str = "Speaker",
        pipeline: Any | None = None,
    ) -> None:
        self._hf_token = (hf_token or "").strip() or None
        self._model = model
        self._speaker_prefix = speaker_prefix
        self._pipeline = pipeline

    @property
    def name(self) -> str:
        return "local:pyannote"

    @property
    def model_name(self) -> str:
        return self._model

    def is_available(self) -> bool:
        if self._pipeline is not None:
            return True
        if not self._hf_token:
            return False
        return importlib.util.find_spec("pyannote.audio") is not None

    def _get_pipeline(self) -> Any:
        if self._pipeline is not None:
            return self._pipeline
        if not self._hf_token:
            raise ProviderNotAvailableError(
                "HF_TOKEN is not configured in .env.local or environment variables for pyannote diarization."
            )
        try:
            from pyannote.audio import Pipeline  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ProviderNotAvailableError(
                "pyannote.audio is not installed. Install it with: uv sync --extra diarization"
            ) from exc

        try:
            self._pipeline = Pipeline.from_pretrained(self._model, use_auth_token=self._hf_token)
            if self._pipeline is None:
                raise ProviderNotAvailableError(
                    f"Failed to load pyannote pipeline '{self._model}'. Check HF_TOKEN permissions."
                )
            return self._pipeline
        except ProviderNotAvailableError:
            raise
        except Exception as exc:
            raise DiarizationError(f"Failed to initialize pyannote pipeline '{self._model}': {exc}") from exc

    def diarize_file(
        self,
        audio_path: str | Path,
        *,
        num_speakers: int | None = None,
        min_speakers: int = 1,
        max_speakers: int = 6,
        segments: list[TranscriptSegment] | None = None,
    ) -> DiarizationResult:
        del segments  # pyannote performs its own full-audio segmentation
        path = Path(audio_path)
        if not path.is_file():
            raise DiarizationError(f"Audio file not found for diarization: {path}")

        pipeline = self._get_pipeline()
        kwargs: dict[str, Any] = {}
        if num_speakers is not None:
            kwargs["num_speakers"] = num_speakers
        else:
            kwargs["min_speakers"] = min_speakers
            kwargs["max_speakers"] = max_speakers

        try:
            annotation = pipeline(str(path), **kwargs)
        except Exception as exc:
            raise DiarizationError(f"pyannote diarization failed: {exc}") from exc

        raw_turns: list[SpeakerTurn] = []
        try:
            for segment, _, speaker_label in annotation.itertracks(yield_label=True):
                raw_turns.append(
                    SpeakerTurn(
                        start=float(segment.start),
                        end=float(segment.end),
                        speaker=str(speaker_label),
                    )
                )
        except Exception as exc:
            raise DiarizationError(f"Failed to parse pyannote diarization output: {exc}") from exc

        turns = _canonicalize_speaker_labels(raw_turns, prefix=self._speaker_prefix)
        return DiarizationResult(
            turns=turns,
            provider=self.name,
            model=self.model_name,
        )
