"""PyAV-based audio/video file validation, decoding, and 16kHz mono WAV normalization.

Decodes mp3, wav, m4a, flac, ogg, webm, mp4, and other formats without requiring
a separate system ffmpeg installation.
"""

from __future__ import annotations

import wave
from pathlib import Path

import av
import numpy as np

from audio2text.exceptions import AudioLoadError
from audio2text.models import AudioInfo

SUPPORTED_AUDIO_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".wav",
        ".mp3",
        ".m4a",
        ".flac",
        ".ogg",
        ".opus",
        ".webm",
        ".aac",
        ".wma",
        ".mp4",
        ".mkv",
        ".mov",
    }
)


def discover_audio_files(
    target: str | Path,
    *,
    recursive: bool = False,
    extensions: frozenset[str] = SUPPORTED_AUDIO_EXTENSIONS,
) -> list[Path]:
    """Discover supported audio files from a single file path or directory."""
    path = Path(target)
    if not path.exists():
        raise AudioLoadError(f"Target path not found: {path}")

    if path.is_file():
        return [path]

    if not path.is_dir():
        raise AudioLoadError(f"Target is neither a file nor a directory: {path}")

    pattern = "**/*" if recursive else "*"
    files = sorted(
        item
        for item in path.glob(pattern)
        if item.is_file() and item.suffix.lower() in extensions
    )
    if not files:
        raise AudioLoadError(f"No supported audio files found in directory: {path}")
    return files


class AudioLoader:
    """Standalone audio file loader."""

    def __init__(self, target_sample_rate: int = 16000) -> None:
        if target_sample_rate <= 0:
            raise AudioLoadError(f"Sample rate must be positive: {target_sample_rate}")
        self.target_sample_rate = target_sample_rate

    def _validate_path(self, path: str | Path) -> Path:
        file_path = Path(path)
        if not file_path.exists():
            raise AudioLoadError(f"Audio file not found: {file_path}")
        if not file_path.is_file():
            raise AudioLoadError(f"Audio path is not a file: {file_path}")
        try:
            size = file_path.stat().st_size
        except OSError as exc:
            raise AudioLoadError(f"Failed to stat file: {file_path}") from exc
        if size == 0:
            raise AudioLoadError(f"Audio file is empty (0 bytes): {file_path}")
        return file_path

    def inspect(self, path: str | Path) -> AudioInfo:
        """Inspect audio metadata (duration, sample rate, channels, size)."""
        file_path = self._validate_path(path)
        size_bytes = file_path.stat().st_size

        try:
            with av.open(str(file_path)) as container:
                if not container.streams.audio:
                    raise AudioLoadError(f"No audio stream found in file: {file_path}")
                stream = container.streams.audio[0]
                cctx = getattr(stream, "codec_context", None)
                sample_rate = int(
                    (cctx.rate if cctx is not None else stream.rate) or self.target_sample_rate
                )
                channels = int((cctx.channels if cctx is not None else stream.channels) or 1)

                duration: float | None = None
                if stream.duration is not None and stream.time_base is not None:
                    duration = float(stream.duration * stream.time_base)
                elif container.duration is not None:
                    duration = float(container.duration / av.time_base)

                if duration is None or duration <= 0:
                    total_samples = 0
                    for frame in container.decode(stream):
                        total_samples += frame.samples
                    duration = total_samples / float(sample_rate) if sample_rate > 0 else 0.0

                return AudioInfo(
                    path=str(file_path),
                    duration=round(max(duration, 0.0), 3),
                    sample_rate=sample_rate,
                    channels=channels,
                    size_bytes=size_bytes,
                )
        except AudioLoadError:
            raise
        except (av.FFmpegError, OSError, ValueError) as exc:
            raise AudioLoadError(f"Failed to inspect audio file ({file_path}): {exc}") from exc

    def load_pcm(
        self,
        path: str | Path,
        *,
        sample_rate: int | None = None,
    ) -> tuple[np.ndarray, AudioInfo]:
        """Decode an audio/video file to a mono float32 PCM array in [-1.0, 1.0]."""
        file_path = self._validate_path(path)
        out_rate = sample_rate or self.target_sample_rate
        if out_rate <= 0:
            raise AudioLoadError(f"Sample rate must be positive: {out_rate}")

        size_bytes = file_path.stat().st_size
        chunks: list[np.ndarray] = []

        try:
            with av.open(str(file_path)) as container:
                if not container.streams.audio:
                    raise AudioLoadError(f"No audio stream found in file: {file_path}")
                stream = container.streams.audio[0]
                resampler = av.AudioResampler(
                    format="fltp",
                    layout="mono",
                    rate=out_rate,
                )

                for frame in container.decode(stream):
                    for resampled in resampler.resample(frame):
                        arr = resampled.to_ndarray()
                        if arr.ndim > 1:
                            arr = arr[0]
                        chunks.append(np.asarray(arr, dtype=np.float32).reshape(-1))

                for flushed in resampler.resample(None):
                    arr = flushed.to_ndarray()
                    if arr.ndim > 1:
                        arr = arr[0]
                    chunks.append(np.asarray(arr, dtype=np.float32).reshape(-1))
        except AudioLoadError:
            raise
        except (av.FFmpegError, OSError, ValueError) as exc:
            raise AudioLoadError(f"Failed to decode audio file ({file_path}): {exc}") from exc

        if not chunks:
            raise AudioLoadError(f"No audio samples decoded from file: {file_path}")

        samples = np.concatenate(chunks, axis=0)
        if samples.size == 0:
            raise AudioLoadError(f"Decoded audio sample length is 0: {file_path}")

        samples = np.clip(samples, -1.0, 1.0).astype(np.float32, copy=False)
        duration = round(float(samples.size) / float(out_rate), 3)
        info = AudioInfo(
            path=str(file_path),
            duration=duration,
            sample_rate=out_rate,
            channels=1,
            size_bytes=size_bytes,
        )
        return samples, info

    @staticmethod
    def write_wav(
        samples: np.ndarray,
        output_path: str | Path,
        *,
        sample_rate: int = 16000,
    ) -> int:
        """Write a float32 mono PCM array to a 16-bit PCM WAV file and return byte size."""
        if sample_rate <= 0:
            raise AudioLoadError(f"Sample rate must be positive: {sample_rate}")
        if samples.size == 0:
            raise AudioLoadError("Cannot write empty audio samples.")

        dest = Path(output_path)
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            clipped = np.clip(np.asarray(samples, dtype=np.float32).reshape(-1), -1.0, 1.0)
            pcm16 = (clipped * 32767.0).astype("<i2")
            with wave.open(str(dest), "wb") as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(sample_rate)
                wav_file.writeframes(pcm16.tobytes())
            return dest.stat().st_size
        except OSError as exc:
            raise AudioLoadError(f"Failed to write WAV file ({dest}): {exc}") from exc

    def convert_to_wav(
        self,
        source_path: str | Path,
        output_path: str | Path,
        *,
        sample_rate: int | None = None,
    ) -> AudioInfo:
        """Convert any supported audio/video file to 16-bit mono WAV."""
        out_rate = sample_rate or self.target_sample_rate
        samples, info = self.load_pcm(source_path, sample_rate=out_rate)
        size_bytes = self.write_wav(samples, output_path, sample_rate=out_rate)
        return AudioInfo(
            path=str(output_path),
            duration=info.duration,
            sample_rate=out_rate,
            channels=1,
            size_bytes=size_bytes,
        )
