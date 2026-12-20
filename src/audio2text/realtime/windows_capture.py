"""Windows real-time audio capture backends (sounddevice mic + WASAPI loopback)."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

import numpy as np

from audio2text.exceptions import AudioCaptureError
from audio2text.realtime.base import AudioCaptureBackend, ChunkCallback
from audio2text.realtime.models import AudioChannel, AudioDeviceInfo, RealtimeAudioChunk

logger = logging.getLogger(__name__)


class SoundDeviceMicCapture(AudioCaptureBackend):
    """Cross-platform microphone capture backend using sounddevice."""

    def __init__(
        self,
        *,
        device: int | str | None = None,
        sample_rate: int = 16000,
        block_duration_seconds: float = 0.25,
        channel: AudioChannel = "me",
    ) -> None:
        if sample_rate <= 0:
            raise AudioCaptureError(f"Sample rate must be positive: {sample_rate}")
        self._device = device
        self._sample_rate = sample_rate
        self._block_size = max(1, int(sample_rate * block_duration_seconds))
        self._channel: AudioChannel = channel
        self._stream: Any | None = None
        self._running = False
        self._start_time = 0.0

    @property
    def is_running(self) -> bool:
        return self._running

    def list_devices(self) -> list[AudioDeviceInfo]:
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise AudioCaptureError(
                "'sounddevice' is not installed for microphone capture."
            ) from exc

        try:
            raw_devices = sd.query_devices()
            default_in = sd.default.device[0] if isinstance(sd.default.device, (list, tuple)) else None
        except Exception as exc:
            raise AudioCaptureError(f"Failed to query audio input devices: {exc}") from exc

        result: list[AudioDeviceInfo] = []
        for idx, dev in enumerate(raw_devices):
            max_in = int(dev.get("max_input_channels", 0))
            if max_in <= 0:
                continue
            result.append(
                AudioDeviceInfo(
                    id=str(idx),
                    name=str(dev.get("name", f"Input {idx}")),
                    channels=max_in,
                    sample_rate=int(dev.get("default_samplerate", self._sample_rate)),
                    is_loopback=False,
                    is_default=(idx == default_in),
                    backend="sounddevice",
                )
            )
        return result

    def start(self, callback: ChunkCallback) -> None:
        if self._running:
            return
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise AudioCaptureError(
                "'sounddevice' is not installed for microphone capture."
            ) from exc

        self._start_time = time.monotonic()

        def _sd_callback(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
            if not self._running:
                return
            mono = np.mean(indata, axis=1).astype(np.float32) if indata.ndim > 1 else indata.astype(np.float32)
            chunk = RealtimeAudioChunk(
                samples=mono.copy(),
                sample_rate=self._sample_rate,
                timestamp=round(time.monotonic() - self._start_time, 3),
                channel=self._channel,
            )
            callback(chunk)

        try:
            self._stream = sd.InputStream(
                device=self._device,
                samplerate=self._sample_rate,
                channels=1,
                dtype="float32",
                blocksize=self._block_size,
                callback=_sd_callback,
            )
            self._running = True
            self._stream.start()
        except Exception as exc:
            self._running = False
            self._stream = None
            raise AudioCaptureError(f"Failed to start microphone capture stream: {exc}") from exc

    def stop(self) -> None:
        self._running = False
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception as exc:
                raise AudioCaptureError(f"Error closing microphone stream: {exc}") from exc
            finally:
                self._stream = None


class WindowsWASAPILoopbackCapture(AudioCaptureBackend):
    """Windows WASAPI Loopback system audio capture backend (no virtual cable required)."""

    def __init__(
        self,
        *,
        device: int | str | None = None,
        block_duration_seconds: float = 0.25,
        channel: AudioChannel = "remote",
    ) -> None:
        self._device = device
        self._block_duration = max(0.05, block_duration_seconds)
        self._channel: AudioChannel = channel
        self._running = False
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def is_running(self) -> bool:
        return self._running

    def _import_pyaudio(self) -> Any:
        try:
            import pyaudiowpatch as pyaudio

            return pyaudio
        except ImportError as exc:
            raise AudioCaptureError(
                "'pyaudiowpatch' is not installed for Windows system audio capture."
            ) from exc

    def list_devices(self) -> list[AudioDeviceInfo]:
        pyaudio = self._import_pyaudio()
        p = pyaudio.PyAudio()
        try:
            devices: list[AudioDeviceInfo] = []
            for dev in p.get_loopback_device_info_generator():
                devices.append(
                    AudioDeviceInfo(
                        id=str(dev["index"]),
                        name=str(dev.get("name", "WASAPI Loopback")),
                        channels=int(dev.get("maxInputChannels", 2)),
                        sample_rate=int(dev.get("defaultSampleRate", 48000)),
                        is_loopback=True,
                        is_default=False,
                        backend="wasapi-loopback",
                    )
                )
            return devices
        except Exception as exc:
            raise AudioCaptureError(f"Failed to list Windows WASAPI loopback devices: {exc}") from exc
        finally:
            p.terminate()

    def _resolve_loopback_device(self, p: Any) -> dict[str, Any]:
        if self._device is not None:
            target = str(self._device)
            for dev in p.get_loopback_device_info_generator():
                if str(dev["index"]) == target or target.lower() in str(dev.get("name", "")).lower():
                    return dict(dev)
            raise AudioCaptureError(f"Requested WASAPI loopback device not found: {self._device}")

        default_speakers = p.get_default_wasapi_loopback()
        if not default_speakers:
            raise AudioCaptureError("Default Windows WASAPI loopback device not found.")
        return dict(default_speakers)

    def start(self, callback: ChunkCallback) -> None:
        if self._running:
            return
        pyaudio = self._import_pyaudio()

        p = pyaudio.PyAudio()
        try:
            dev_info = self._resolve_loopback_device(p)
            channels = max(1, int(dev_info.get("maxInputChannels", 2)))
            sample_rate = max(8000, int(dev_info.get("defaultSampleRate", 48000)))
            frames_per_buffer = max(256, int(sample_rate * self._block_duration))
            stream = p.open(
                format=pyaudio.paInt16,
                channels=channels,
                rate=sample_rate,
                input=True,
                input_device_index=int(dev_info["index"]),
                frames_per_buffer=frames_per_buffer,
            )
        except AudioCaptureError:
            p.terminate()
            raise
        except Exception as exc:
            p.terminate()
            raise AudioCaptureError(f"Failed to open WASAPI loopback stream: {exc}") from exc

        self._stop_event.clear()
        self._running = True
        start_time = time.monotonic()

        def _loop() -> None:
            try:
                while not self._stop_event.is_set():
                    raw = stream.read(frames_per_buffer, exception_on_overflow=False)
                    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                    if channels > 1:
                        pcm = pcm.reshape(-1, channels).mean(axis=1)
                    callback(
                        RealtimeAudioChunk(
                            samples=pcm,
                            sample_rate=sample_rate,
                            timestamp=round(time.monotonic() - start_time, 3),
                            channel=self._channel,
                        )
                    )
            except Exception as exc:
                logger.warning("WASAPI loopback capture loop stopped unexpectedly: %s", exc)
            finally:
                try:
                    stream.stop_stream()
                    stream.close()
                except Exception as close_exc:
                    logger.debug("Error closing WASAPI loopback stream: %s", close_exc)
                finally:
                    p.terminate()
                    self._running = False

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._running = False
