"""Abstract audio capture interface and synthetic replay backend."""

from __future__ import annotations

import logging
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path

import numpy as np

from audio2text.audio.loader import AudioLoader
from audio2text.exceptions import AudioCaptureError, AudioLoadError
from audio2text.realtime.models import AudioChannel, AudioDeviceInfo, RealtimeAudioChunk

logger = logging.getLogger(__name__)
ChunkCallback = Callable[[RealtimeAudioChunk], None]


class AudioCaptureBackend(ABC):
    """Abstract base class for OS-specific real-time audio capture backends."""

    @property
    @abstractmethod
    def is_running(self) -> bool:
        """Whether the capture stream is currently running."""

    @abstractmethod
    def list_devices(self) -> list[AudioDeviceInfo]:
        """List available audio devices for this backend."""

    @abstractmethod
    def start(self, callback: ChunkCallback) -> None:
        """Start capturing audio and invoke callback for each frame."""

    @abstractmethod
    def stop(self) -> None:
        """Stop capturing audio safely."""


class DualChannelCapture(AudioCaptureBackend):
    """Runs multiple capture backends concurrently (e.g., mic 'me' + loopback 'remote')."""

    def __init__(self, backends: list[AudioCaptureBackend]) -> None:
        if not backends:
            raise AudioCaptureError("At least one capture backend is required.")
        self._backends = backends
        self._running = False

    @property
    def is_running(self) -> bool:
        return self._running

    def list_devices(self) -> list[AudioDeviceInfo]:
        devices: list[AudioDeviceInfo] = []
        for backend in self._backends:
            devices.extend(backend.list_devices())
        return devices

    def start(self, callback: ChunkCallback) -> None:
        if self._running:
            return
        started: list[AudioCaptureBackend] = []
        try:
            for backend in self._backends:
                backend.start(callback)
                started.append(backend)
            self._running = True
        except Exception as exc:
            for backend in started:
                try:
                    backend.stop()
                except Exception as stop_exc:
                    logger.warning("Failed to stop capture backend during rollback: %s", stop_exc)
            raise AudioCaptureError(f"Failed to start dual-channel capture: {exc}") from exc

    def stop(self) -> None:
        errors: list[Exception] = []
        for backend in self._backends:
            try:
                backend.stop()
            except Exception as exc:
                errors.append(exc)
        self._running = False
        if errors:
            raise AudioCaptureError(f"Error stopping capture backend: {errors[0]}") from errors[0]


class SyntheticCaptureBackend(AudioCaptureBackend):
    """Synthetic audio capture backend for tests and real-time file replay."""

    def __init__(
        self,
        *,
        chunks: list[RealtimeAudioChunk] | None = None,
        sample_rate: int = 16000,
        channel: AudioChannel = "me",
        interval_seconds: float = 0.0,
    ) -> None:
        self._chunks = list(chunks or [])
        self._sample_rate = sample_rate
        self._channel = channel
        self._interval_seconds = max(0.0, interval_seconds)
        self._running = False
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    @classmethod
    def from_audio_file(
        cls,
        audio_path: str | Path,
        *,
        sample_rate: int = 16000,
        frame_duration_seconds: float = 0.25,
        channel: AudioChannel = "remote",
        realtime_pace: bool = False,
    ) -> SyntheticCaptureBackend:
        """Create a synthetic stream replaying an audio file frame by frame."""
        try:
            samples, _ = AudioLoader(target_sample_rate=sample_rate).load_pcm(
                audio_path,
                sample_rate=sample_rate,
            )
        except AudioLoadError as exc:
            raise AudioCaptureError(f"Failed to load replay audio file: {exc}") from exc

        frame_size = max(1, int(sample_rate * frame_duration_seconds))
        chunks: list[RealtimeAudioChunk] = []
        for offset in range(0, samples.size, frame_size):
            frame = samples[offset : offset + frame_size]
            chunks.append(
                RealtimeAudioChunk(
                    samples=frame,
                    sample_rate=sample_rate,
                    timestamp=offset / float(sample_rate),
                    channel=channel,
                )
            )
        return cls(
            chunks=chunks,
            sample_rate=sample_rate,
            channel=channel,
            interval_seconds=frame_duration_seconds if realtime_pace else 0.0,
        )

    @property
    def is_running(self) -> bool:
        return self._running

    def list_devices(self) -> list[AudioDeviceInfo]:
        return [
            AudioDeviceInfo(
                id="synthetic-0",
                name="Synthetic Capture Device",
                channels=1,
                sample_rate=self._sample_rate,
                is_loopback=self._channel == "remote",
                is_default=True,
                backend="synthetic",
            )
        ]

    def start(self, callback: ChunkCallback) -> None:
        if self._running:
            return
        self._stop_event.clear()
        self._running = True

        def _worker() -> None:
            try:
                for chunk in self._chunks:
                    if self._stop_event.is_set():
                        break
                    callback(chunk)
                    if self._interval_seconds > 0:
                        time.sleep(self._interval_seconds)
            finally:
                self._running = False

        self._thread = threading.Thread(target=_worker, daemon=True)
        self._thread.start()

    def join(self, timeout: float | None = None) -> None:
        """Wait for the synthetic playback thread to finish."""
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._running = False
