"""Cloud OpenAI Audio Transcription API provider.

Automatically splits long or >25 MB audio files using AudioChunker and merges
chunk timestamps back into a single TranscriptResult.
"""

from __future__ import annotations

import io
import tempfile
import wave
from pathlib import Path
from typing import Any

import numpy as np

from audio2text.audio.chunker import AudioChunker
from audio2text.audio.loader import AudioLoader
from audio2text.config import validate_language_code
from audio2text.exceptions import (
    AudioChunkError,
    AudioLoadError,
    ProviderExecutionError,
    ProviderNotAvailableError,
)
from audio2text.models import AudioInfo, TranscriptResult, TranscriptSegment
from audio2text.providers.base import STTProvider

_OPENAI_NATIVE_EXTENSIONS: frozenset[str] = frozenset(
    {".flac", ".mp3", ".mp4", ".mpeg", ".mpga", ".m4a", ".ogg", ".wav", ".webm"}
)


def _extract_attr(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


class OpenAIProvider(STTProvider):
    """Cloud STT provider powered by the OpenAI Audio Transcription API."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = "gpt-transcribe",
        timeout: float = 120.0,
        chunk_duration_seconds: float = 600.0,
        max_upload_bytes: int = 24 * 1024 * 1024,
        client: Any | None = None,
        loader: AudioLoader | None = None,
        chunker: AudioChunker | None = None,
    ) -> None:
        self._api_key = api_key.strip() if isinstance(api_key, str) and api_key.strip() else None
        self._model = model
        self._timeout = timeout
        self._client = client
        self._loader = loader or AudioLoader(target_sample_rate=16000)
        self._chunker = chunker or AudioChunker(
            chunk_duration_seconds=chunk_duration_seconds,
            max_chunk_bytes=max_upload_bytes,
            sample_rate=16000,
            loader=self._loader,
        )

    @property
    def name(self) -> str:
        return "cloud:openai"

    @property
    def model_name(self) -> str:
        return self._model

    def is_available(self) -> bool:
        if self._client is not None:
            return True
        if not self._api_key:
            return False
        try:
            import openai  # noqa: F401

            return True
        except ImportError:
            return False

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self._api_key:
            raise ProviderNotAvailableError(
                "OPENAI_API_KEY is not set. Configure it in .env.local or your environment."
            )
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ProviderNotAvailableError("'openai' package is not installed.") from exc

        self._client = OpenAI(api_key=self._api_key, timeout=self._timeout)
        return self._client

    def _call_transcription_payload(
        self,
        file_payload: Any,
        *,
        language: str,
        prompt: str | None,
        duration_hint: float,
    ) -> tuple[list[TranscriptSegment], str, float]:
        client = self._get_client()
        use_verbose = self._model == "whisper-1"

        request_kwargs: dict[str, Any] = {
            "model": self._model,
            "response_format": "verbose_json" if use_verbose else "json",
        }
        if use_verbose:
            request_kwargs["timestamp_granularities"] = ["segment"]
        if language != "auto":
            request_kwargs["language"] = language
        if prompt:
            request_kwargs["prompt"] = prompt

        try:
            import openai as openai_pkg

            connection_errors: tuple[type[BaseException], ...] = (
                openai_pkg.APIConnectionError,
                openai_pkg.APITimeoutError,
                openai_pkg.AuthenticationError,
            )
            api_errors: tuple[type[BaseException], ...] = (openai_pkg.APIError,)
        except ImportError:
            connection_errors = (ConnectionError, TimeoutError)
            api_errors = ()

        try:
            response = client.audio.transcriptions.create(
                file=file_payload,
                **request_kwargs,
            )
        except connection_errors as exc:
            raise ProviderNotAvailableError(
                f"OpenAI API connection or authentication failed (offline or invalid key): {exc}"
            ) from exc
        except api_errors as exc:
            raise ProviderExecutionError(f"OpenAI API request failed: {exc}") from exc
        except (ConnectionError, TimeoutError) as exc:
            raise ProviderNotAvailableError(f"Network connection failed: {exc}") from exc
        except Exception as exc:
            raise ProviderExecutionError(
                f"Unexpected error during OpenAI STT request: {exc}"
            ) from exc

        detected_lang = str(
            _extract_attr(response, "language")
            or ("unknown" if language == "auto" else language)
        )
        duration = float(_extract_attr(response, "duration") or duration_hint)
        raw_segments = _extract_attr(response, "segments")

        seg_lang = None if detected_lang == "unknown" else detected_lang
        segments: list[TranscriptSegment] = []
        if raw_segments:
            for item in raw_segments:
                seg_text = str(_extract_attr(item, "text", "")).strip()
                if not seg_text:
                    continue
                start = max(0.0, round(float(_extract_attr(item, "start", 0.0)), 3))
                end = max(start, round(float(_extract_attr(item, "end", start)), 3))
                segments.append(
                    TranscriptSegment(
                        start=start,
                        end=end,
                        text=seg_text,
                        language=seg_lang,
                        speaker=None,
                    )
                )
        else:
            full_text = str(_extract_attr(response, "text", "")).strip()
            if full_text:
                segments.append(
                    TranscriptSegment(
                        start=0.0,
                        end=round(max(duration, 0.0), 3),
                        text=full_text,
                        language=seg_lang,
                        speaker=None,
                    )
                )

        return segments, detected_lang, duration

    def _call_transcription_api(
        self,
        file_path: Path,
        *,
        language: str,
        prompt: str | None,
        duration_hint: float,
    ) -> tuple[list[TranscriptSegment], str, float]:
        try:
            with file_path.open("rb") as audio_file:
                return self._call_transcription_payload(
                    audio_file,
                    language=language,
                    prompt=prompt,
                    duration_hint=duration_hint,
                )
        except OSError as exc:
            raise ProviderExecutionError(
                f"Failed to open audio file for upload ({file_path}): {exc}"
            ) from exc

    def transcribe_pcm(
        self,
        samples: np.ndarray,
        sample_rate: int = 16000,
        *,
        language: str = "auto",
        prompt: str | None = None,
    ) -> TranscriptResult:
        """Upload an in-memory WAV buffer directly to OpenAI STT with zero disk I/O."""
        normalized_lang = validate_language_code(language, allow_auto=True)
        if samples.size == 0:
            raise ProviderExecutionError("PCM audio buffer cannot be empty.")
        if sample_rate <= 0:
            raise ProviderExecutionError(f"Sample rate must be positive: {sample_rate}")

        clipped = np.clip(np.asarray(samples, dtype=np.float32).reshape(-1), -1.0, 1.0)
        pcm16 = (clipped * 32767.0).astype("<i2")
        duration_hint = float(clipped.size) / float(sample_rate)

        wav_buf = io.BytesIO()
        with wave.open(wav_buf, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(pcm16.tobytes())
        wav_bytes = wav_buf.getvalue()

        segments, detected_lang, duration = self._call_transcription_payload(
            ("chunk.wav", wav_bytes, "audio/wav"),
            language=normalized_lang,
            prompt=prompt,
            duration_hint=duration_hint,
        )
        full_text = " ".join(seg.text for seg in segments).strip()
        return TranscriptResult(
            text=full_text,
            segments=segments,
            language=detected_lang,
            duration=round(max(duration, duration_hint), 3),
            provider=self.name,
            model=self._model,
            source_path=None,
        )

    def transcribe_file(
        self,
        audio_path: str | Path,
        *,
        language: str = "auto",
        prompt: str | None = None,
    ) -> TranscriptResult:
        normalized_lang = validate_language_code(language, allow_auto=True)
        source = Path(audio_path)

        try:
            audio_info: AudioInfo = self._loader.inspect(source)
        except AudioLoadError as exc:
            raise ProviderExecutionError(f"Audio file validation failed: {exc}") from exc

        if self._chunker.needs_chunking(audio_info):
            try:
                with self._chunker.split_temp(source) as chunks:
                    merged_segments: list[TranscriptSegment] = []
                    detected_lang = "unknown" if normalized_lang == "auto" else normalized_lang
                    for chunk in chunks:
                        chunk_segments, chunk_lang, _ = self._call_transcription_api(
                            Path(chunk.audio_path),
                            language=normalized_lang,
                            prompt=prompt,
                            duration_hint=chunk.duration,
                        )
                        if detected_lang == "unknown" and chunk_lang != "unknown":
                            detected_lang = chunk_lang
                        for seg in chunk_segments:
                            merged_segments.append(seg.shifted(chunk.start_offset))
            except AudioChunkError as exc:
                raise ProviderExecutionError(f"Audio chunking failed: {exc}") from exc

            full_text = " ".join(seg.text for seg in merged_segments).strip()
            return TranscriptResult(
                text=full_text,
                segments=merged_segments,
                language=detected_lang,
                duration=audio_info.duration,
                provider=self.name,
                model=self._model,
                source_path=str(source),
            )

        if source.suffix.lower() not in _OPENAI_NATIVE_EXTENSIONS:
            try:
                with tempfile.TemporaryDirectory(prefix="audio2text_oai_") as tmp_dir:
                    wav_path = Path(tmp_dir) / f"{source.stem}.wav"
                    wav_info = self._loader.convert_to_wav(source, wav_path)
                    segments, detected_lang, duration = self._call_transcription_api(
                        wav_path,
                        language=normalized_lang,
                        prompt=prompt,
                        duration_hint=wav_info.duration,
                    )
            except AudioLoadError as exc:
                raise ProviderExecutionError(f"Failed to convert audio to temporary WAV: {exc}") from exc
        else:
            segments, detected_lang, duration = self._call_transcription_api(
                source,
                language=normalized_lang,
                prompt=prompt,
                duration_hint=audio_info.duration,
            )

        full_text = " ".join(seg.text for seg in segments).strip()
        return TranscriptResult(
            text=full_text,
            segments=segments,
            language=detected_lang,
            duration=round(max(duration, audio_info.duration), 3),
            provider=self.name,
            model=self._model,
            source_path=str(source),
        )
