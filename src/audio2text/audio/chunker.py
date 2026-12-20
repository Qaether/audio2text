"""Silence-aware audio chunker for long recordings and upload size limits (e.g. 25 MB)."""

from __future__ import annotations

import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from audio2text.audio.loader import AudioLoader
from audio2text.exceptions import AudioChunkError, AudioLoadError
from audio2text.models import AudioChunk, AudioInfo


class AudioChunker:
    """Standalone audio file splitter."""

    def __init__(
        self,
        *,
        chunk_duration_seconds: float = 600.0,
        max_chunk_bytes: int = 24 * 1024 * 1024,
        sample_rate: int = 16000,
        silence_search_window_seconds: float = 5.0,
        loader: AudioLoader | None = None,
    ) -> None:
        if chunk_duration_seconds <= 0:
            raise AudioChunkError(
                f"chunk_duration_seconds must be positive: {chunk_duration_seconds}"
            )
        if max_chunk_bytes <= 4096:
            raise AudioChunkError(f"max_chunk_bytes is too small: {max_chunk_bytes}")
        if sample_rate <= 0:
            raise AudioChunkError(f"sample_rate must be positive: {sample_rate}")

        self.chunk_duration_seconds = chunk_duration_seconds
        self.max_chunk_bytes = max_chunk_bytes
        self.sample_rate = sample_rate
        self.silence_search_window_seconds = max(0.0, silence_search_window_seconds)
        self.loader = loader or AudioLoader(target_sample_rate=sample_rate)

    def needs_chunking(self, audio_info: AudioInfo) -> bool:
        """Return True if the file exceeds configured size or duration limits."""
        return (
            audio_info.size_bytes > self.max_chunk_bytes
            or audio_info.duration > self.chunk_duration_seconds
        )

    def _effective_max_samples(self) -> int:
        bytes_per_second = self.sample_rate * 2
        max_seconds_by_size = (self.max_chunk_bytes - 1024) / float(bytes_per_second)
        effective_seconds = min(self.chunk_duration_seconds, max_seconds_by_size)
        return max(1, int(effective_seconds * self.sample_rate))

    def _find_quiet_split_index(
        self,
        samples: np.ndarray,
        start_idx: int,
        target_end_idx: int,
    ) -> int:
        """Locate the lowest-energy split boundary within the trailing 25% of a chunk."""
        chunk_len = target_end_idx - start_idx
        window_samples = min(
            int(self.silence_search_window_seconds * self.sample_rate),
            chunk_len // 4,
        )
        frame_size = max(1, int(0.05 * self.sample_rate))

        search_start = max(start_idx + frame_size, target_end_idx - window_samples)
        if target_end_idx - search_start < frame_size * 2:
            return target_end_idx

        segment = samples[search_start:target_end_idx]
        num_frames = segment.size // frame_size
        if num_frames <= 0:
            return target_end_idx

        reshaped = segment[: num_frames * frame_size].reshape(num_frames, frame_size)
        rms = np.sqrt(np.mean(reshaped * reshaped, axis=1))
        min_frame_idx = int(np.argmin(rms))
        return search_start + min_frame_idx * frame_size + (frame_size // 2)

    def split_file(
        self,
        source_path: str | Path,
        output_dir: str | Path,
    ) -> list[AudioChunk]:
        """Split an audio file into one or more WAV chunks."""
        dest_dir = Path(output_dir)
        try:
            dest_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise AudioChunkError(f"Failed to create chunk output directory: {dest_dir}") from exc

        try:
            samples, _ = self.loader.load_pcm(source_path, sample_rate=self.sample_rate)
        except AudioLoadError as exc:
            raise AudioChunkError(f"Failed to load audio for chunking: {exc}") from exc

        total_samples = samples.size
        max_samples = self._effective_max_samples()
        chunks: list[AudioChunk] = []

        start_idx = 0
        chunk_index = 0

        while start_idx < total_samples:
            raw_end_idx = min(start_idx + max_samples, total_samples)
            if raw_end_idx < total_samples:
                end_idx = self._find_quiet_split_index(samples, start_idx, raw_end_idx)
                if end_idx <= start_idx:
                    end_idx = raw_end_idx
            else:
                end_idx = total_samples

            chunk_samples = samples[start_idx:end_idx]
            chunk_path = dest_dir / f"chunk_{chunk_index:04d}.wav"

            try:
                size_bytes = self.loader.write_wav(
                    chunk_samples,
                    chunk_path,
                    sample_rate=self.sample_rate,
                )
            except AudioLoadError as exc:
                raise AudioChunkError(f"Failed to write chunk file ({chunk_path}): {exc}") from exc

            chunks.append(
                AudioChunk(
                    index=chunk_index,
                    start_offset=round(start_idx / float(self.sample_rate), 3),
                    end_offset=round(end_idx / float(self.sample_rate), 3),
                    audio_path=str(chunk_path),
                    size_bytes=size_bytes,
                )
            )
            start_idx = end_idx
            chunk_index += 1

        if not chunks:
            raise AudioChunkError(f"No audio chunks produced for: {source_path}")
        return chunks

    @contextmanager
    def split_temp(self, source_path: str | Path) -> Iterator[list[AudioChunk]]:
        """Split chunks into a temporary directory that cleans up automatically on exit."""
        try:
            with tempfile.TemporaryDirectory(prefix="audio2text_chunks_") as tmp_dir:
                yield self.split_file(source_path, tmp_dir)
        except AudioChunkError:
            raise
        except OSError as exc:
            raise AudioChunkError(f"Temporary chunk directory error: {exc}") from exc
