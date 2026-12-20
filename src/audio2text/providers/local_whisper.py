"""Offline local STT provider powered by faster-whisper.

Works without internet access and automatically selects int8 on CPU or float16 on CUDA GPUs.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from audio2text.audio.loader import AudioLoader
from audio2text.config import validate_language_code
from audio2text.exceptions import (
    AudioLoadError,
    ProviderExecutionError,
    ProviderNotAvailableError,
)
from audio2text.models import TranscriptResult, TranscriptSegment
from audio2text.providers.base import STTProvider


def _detect_device_and_compute(device: str, compute_type: str) -> tuple[str, str]:
    """Resolve optimal (device, compute_type) for the current machine."""
    resolved_device = device.strip().lower()
    resolved_compute = compute_type.strip().lower()

    if resolved_device == "auto":
        cuda_available = False
        try:
            import ctranslate2

            cuda_available = ctranslate2.get_cuda_device_count() > 0
        except Exception:
            cuda_available = False
        resolved_device = "cuda" if cuda_available else "cpu"

    if resolved_compute == "auto":
        resolved_compute = "float16" if resolved_device == "cuda" else "int8"

    return resolved_device, resolved_compute


def _resample_linear(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Resample mono PCM using linear interpolation."""
    if src_rate == dst_rate:
        return samples.astype(np.float32, copy=False)
    ratio = dst_rate / float(src_rate)
    new_len = max(1, int(round(samples.size * ratio)))
    old_idx = np.linspace(0.0, samples.size - 1, num=samples.size, dtype=np.float64)
    new_idx = np.linspace(0.0, samples.size - 1, num=new_len, dtype=np.float64)
    return np.interp(new_idx, old_idx, samples).astype(np.float32)


class LocalWhisperProvider(STTProvider):
    """Local offline STT provider using faster-whisper."""

    def __init__(
        self,
        *,
        model_size: str = "small",
        device: str = "auto",
        compute_type: str = "auto",
        vad_filter: bool = True,
        beam_size: int = 5,
        download_root: str | None = None,
        local_files_only: bool = False,
        model_factory: Callable[..., Any] | None = None,
        loader: AudioLoader | None = None,
    ) -> None:
        self._model_size = model_size
        self._device_pref = device
        self._compute_pref = compute_type
        self._vad_filter = vad_filter
        self._beam_size = beam_size
        self._download_root = download_root
        self._local_files_only = local_files_only
        self._model_factory = model_factory
        self._loader = loader or AudioLoader(target_sample_rate=16000)
        self._model: Any | None = None
        self._resolved_device: str | None = None
        self._resolved_compute: str | None = None

    @property
    def name(self) -> str:
        return "local:faster-whisper"

    @property
    def model_name(self) -> str:
        return self._model_size

    def is_available(self) -> bool:
        if self._model_factory is not None:
            return True
        try:
            import faster_whisper  # noqa: F401

            return True
        except ImportError:
            return False

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model

        resolved_device, resolved_compute = _detect_device_and_compute(
            self._device_pref,
            self._compute_pref,
        )
        self._resolved_device = resolved_device
        self._resolved_compute = resolved_compute

        factory = self._model_factory
        if factory is None:
            try:
                from faster_whisper import WhisperModel

                factory = WhisperModel
            except ImportError as exc:
                raise ProviderNotAvailableError(
                    "'faster-whisper' is not installed for local STT."
                ) from exc

        try:
            kwargs: dict[str, Any] = {
                "device": resolved_device,
                "compute_type": resolved_compute,
            }
            if self._download_root is not None:
                kwargs["download_root"] = self._download_root
            if self._local_files_only:
                kwargs["local_files_only"] = True
            self._model = factory(self._model_size, **kwargs)
            return self._model
        except Exception as exc:
            raise ProviderExecutionError(
                f"Failed to load local Whisper model ('{self._model_size}', "
                f"{resolved_device}/{resolved_compute}): {exc}"
            ) from exc

    def _run_inference(
        self,
        audio_input: Any,
        *,
        language: str,
        prompt: str | None,
        source_path: str | None,
        fallback_duration: float,
    ) -> TranscriptResult:
        normalized_lang = validate_language_code(language, allow_auto=True)
        model = self._get_model()

        kwargs: dict[str, Any] = {
            "language": None if normalized_lang == "auto" else normalized_lang,
            "beam_size": self._beam_size,
            "vad_filter": self._vad_filter,
        }
        if prompt:
            kwargs["initial_prompt"] = prompt

        try:
            segments_iter, info = model.transcribe(audio_input, **kwargs)
            detected_language = getattr(info, "language", None) or (
                "unknown" if normalized_lang == "auto" else normalized_lang
            )
            language_prob = getattr(info, "language_probability", None)
            duration = float(getattr(info, "duration", None) or fallback_duration)

            segments: list[TranscriptSegment] = []
            for raw_seg in segments_iter:
                seg_text = str(getattr(raw_seg, "text", "")).strip()
                if not seg_text:
                    continue
                start = max(0.0, round(float(getattr(raw_seg, "start", 0.0)), 3))
                end = max(start, round(float(getattr(raw_seg, "end", start)), 3))
                avg_logprob = getattr(raw_seg, "avg_logprob", None)
                confidence = (
                    round(float(np.exp(avg_logprob)), 4)
                    if isinstance(avg_logprob, (int, float))
                    else None
                )
                segments.append(
                    TranscriptSegment(
                        start=start,
                        end=end,
                        text=seg_text,
                        language=detected_language,
                        speaker=None,
                        confidence=confidence,
                    )
                )

            full_text = " ".join(seg.text for seg in segments).strip()
            return TranscriptResult(
                text=full_text,
                segments=segments,
                language=detected_language,
                language_probability=(
                    round(float(language_prob), 4)
                    if isinstance(language_prob, (int, float))
                    else None
                ),
                duration=round(max(duration, 0.0), 3),
                provider=self.name,
                model=self._model_size,
                source_path=source_path,
            )
        except (ProviderNotAvailableError, ProviderExecutionError):
            raise
        except Exception as exc:
            raise ProviderExecutionError(f"Local STT inference failed: {exc}") from exc

    def transcribe_file(
        self,
        audio_path: str | Path,
        *,
        language: str = "auto",
        prompt: str | None = None,
    ) -> TranscriptResult:
        try:
            samples, audio_info = self._loader.load_pcm(audio_path, sample_rate=16000)
        except AudioLoadError as exc:
            raise ProviderExecutionError(f"Failed to load audio file: {exc}") from exc

        return self._run_inference(
            samples,
            language=language,
            prompt=prompt,
            source_path=str(audio_path),
            fallback_duration=audio_info.duration,
        )

    def transcribe_pcm(
        self,
        samples: np.ndarray,
        sample_rate: int = 16000,
        *,
        language: str = "auto",
        prompt: str | None = None,
    ) -> TranscriptResult:
        if samples.size == 0:
            raise ProviderExecutionError("PCM audio buffer cannot be empty.")
        if sample_rate <= 0:
            raise ProviderExecutionError(f"Sample rate must be positive: {sample_rate}")

        mono = np.asarray(samples, dtype=np.float32).reshape(-1)
        resampled = _resample_linear(mono, sample_rate, 16000)
        duration = float(resampled.size) / 16000.0
        return self._run_inference(
            resampled,
            language=language,
            prompt=prompt,
            source_path=None,
            fallback_duration=duration,
        )
