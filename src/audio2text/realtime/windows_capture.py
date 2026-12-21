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
_TARGET_SAMPLE_RATE = 24000


class _StreamResampler:
    """Stateful FFmpeg (PyAV) Sinc anti-aliasing resampler with NumPy fallback."""

    def __init__(self, source_rate: int, target_rate: int = _TARGET_SAMPLE_RATE) -> None:
        self._source_rate = source_rate
        self._target_rate = target_rate
        self._av_resampler: Any | None = None
        if source_rate != target_rate:
            try:
                import av

                self._av_resampler = av.AudioResampler(
                    format="flt",
                    layout="mono",
                    rate=target_rate,
                )
            except Exception as exc:
                logger.debug("PyAV AudioResampler unavailable, using fallback resampler: %s", exc)

    def process(self, pcm: np.ndarray) -> tuple[np.ndarray, int]:
        if self._source_rate == self._target_rate or pcm.size == 0:
            return pcm, self._source_rate
        if self._av_resampler is not None:
            try:
                import av

                frame = av.AudioFrame.from_ndarray(
                    np.ascontiguousarray(pcm, dtype=np.float32).reshape(1, -1),
                    format="flt",
                    layout="mono",
                )
                frame.sample_rate = self._source_rate
                out_frames = self._av_resampler.resample(frame)
                if out_frames:
                    merged = np.concatenate([f.to_ndarray().reshape(-1) for f in out_frames]).astype(np.float32)
                    return merged, self._target_rate
            except Exception as exc:
                logger.debug("PyAV resample step failed, falling back to NumPy: %s", exc)
        return _resample_mono_to_target(pcm, self._source_rate, self._target_rate)


def _resample_mono_to_target(pcm: np.ndarray, sample_rate: int, target_rate: int = _TARGET_SAMPLE_RATE) -> tuple[np.ndarray, int]:
    """Resample mono float32 PCM directly to 24 kHz (exact 2:1 decimation for 48 kHz)."""
    if sample_rate == target_rate or pcm.size == 0:
        return pcm, sample_rate
    if sample_rate % target_rate == 0:
        factor = sample_rate // target_rate
        usable = (pcm.size // factor) * factor
        if usable > 0:
            return pcm[:usable].reshape(-1, factor).mean(axis=1).astype(np.float32), target_rate
    target_len = max(1, int(round(pcm.size * target_rate / float(sample_rate))))
    x_old = np.linspace(0.0, 1.0, pcm.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, target_len, endpoint=False)
    return np.interp(x_new, x_old, pcm).astype(np.float32), target_rate


class SoundDeviceMicCapture(AudioCaptureBackend):
    """Cross-platform microphone capture backend using sounddevice."""

    def __init__(
        self,
        *,
        device: int | str | None = None,
        sample_rate: int = 16000,
        block_duration_seconds: float = 0.10,
        channel: AudioChannel = "me",
    ) -> None:
        if sample_rate <= 0:
            raise AudioCaptureError(f"Sample rate must be positive: {sample_rate}")
        self._device = device
        self._sample_rate = sample_rate
        self._block_duration = max(0.05, block_duration_seconds)
        self._block_size = max(1, int(sample_rate * self._block_duration))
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

        # Open microphone at its native default_samplerate (e.g. 44.1/48 kHz) because
        # some Windows drivers (e.g. Senary Audio MME) attenuate/drop audio at forced 16 kHz.
        try:
            dev_info = sd.query_devices(self._device, kind="input")
            native_sr = int(dev_info.get("default_samplerate") or self._sample_rate)
            if native_sr <= 0:
                native_sr = self._sample_rate
        except Exception:
            native_sr = self._sample_rate
        native_block = max(1, int(native_sr * self._block_duration))
        resampler = _StreamResampler(native_sr, _TARGET_SAMPLE_RATE)

        def _sd_callback(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
            if not self._running:
                return
            mono = np.mean(indata, axis=1).astype(np.float32) if indata.ndim > 1 else indata.astype(np.float32)
            pcm_out, out_sr = resampler.process(mono.copy())
            chunk = RealtimeAudioChunk(
                samples=pcm_out,
                sample_rate=out_sr,
                timestamp=round(time.monotonic() - self._start_time, 3),
                channel=self._channel,
            )
            callback(chunk)

        try:
            self._stream = sd.InputStream(
                device=self._device,
                samplerate=native_sr,
                channels=1,
                dtype="float32",
                blocksize=native_block,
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
        block_duration_seconds: float = 0.10,
        channel: AudioChannel = "remote",
    ) -> None:
        self._device = device
        self._block_duration = max(0.05, block_duration_seconds)
        self._channel: AudioChannel = channel
        self._running = False
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._stream: Any | None = None
        self._pa: Any | None = None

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
        except AudioCaptureError:
            p.terminate()
            raise
        except Exception as exc:
            p.terminate()
            raise AudioCaptureError(f"Failed to query WASAPI loopback device: {exc}") from exc
        self._stop_event.clear()
        self._running = True
        start_time = time.monotonic()
        last_audio_time = [start_time]
        resampler = _StreamResampler(sample_rate, _TARGET_SAMPLE_RATE)

        def _stream_callback(
            in_data: bytes | None,
            frame_count: int,
            time_info: Any,
            status_flags: int,
        ) -> tuple[None, int]:
            del frame_count, time_info, status_flags
            if self._stop_event.is_set() or not in_data:
                return (None, pyaudio.paComplete if self._stop_event.is_set() else pyaudio.paContinue)
            try:
                pcm = np.frombuffer(in_data, dtype=np.int16).astype(np.float32) / 32768.0
                if channels > 1:
                    pcm = pcm.reshape(-1, channels).mean(axis=1)
                pcm_out, out_sr = resampler.process(pcm)
                now = time.monotonic()
                last_audio_time[0] = now
                callback(
                    RealtimeAudioChunk(
                        samples=pcm_out,
                        sample_rate=out_sr,
                        timestamp=round(now - start_time, 3),
                        channel=self._channel,
                    )
                )
            except Exception as exc:
                logger.warning("WASAPI loopback callback error: %s", exc)
            return (None, pyaudio.paContinue)

        try:
            stream = p.open(
                format=pyaudio.paInt16,
                channels=channels,
                rate=sample_rate,
                input=True,
                input_device_index=int(dev_info["index"]),
                frames_per_buffer=frames_per_buffer,
                stream_callback=_stream_callback,
            )
            stream.start_stream()
        except Exception as exc:
            self._running = False
            p.terminate()
            raise AudioCaptureError(f"Failed to open WASAPI loopback stream: {exc}") from exc

        self._stream = stream
        self._pa = p
        silence_samples = np.zeros(max(1, int(_TARGET_SAMPLE_RATE * self._block_duration)), dtype=np.float32)

        def _heartbeat_loop() -> None:
            # Windows WASAPI loopback stops firing callbacks during silence;
            # emit periodic zero-filled frames so EnergyVAD can detect speech end immediately.
            while not self._stop_event.wait(self._block_duration):
                now = time.monotonic()
                if now - last_audio_time[0] >= self._block_duration:
                    try:
                        callback(
                            RealtimeAudioChunk(
                                samples=silence_samples.copy(),
                                sample_rate=_TARGET_SAMPLE_RATE,
                                timestamp=round(now - start_time, 3),
                                channel=self._channel,
                            )
                        )
                    except Exception as exc:
                        logger.debug("WASAPI silence heartbeat callback error: %s", exc)

        self._thread = threading.Thread(target=_heartbeat_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
        if self._stream is not None:
            try:
                self._stream.stop_stream()
                self._stream.close()
            except Exception as close_exc:
                logger.debug("Error closing WASAPI loopback stream: %s", close_exc)
            finally:
                self._stream = None
        if self._pa is not None:
            try:
                self._pa.terminate()
            except Exception as term_exc:
                logger.debug("Error terminating PyAudio instance: %s", term_exc)
            finally:
                self._pa = None
        self._running = False
