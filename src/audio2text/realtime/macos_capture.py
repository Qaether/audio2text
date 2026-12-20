"""macOS virtual audio adapter for system loopback capture (BlackHole / Loopback)."""

from __future__ import annotations

from audio2text.exceptions import AudioCaptureError
from audio2text.realtime.base import AudioCaptureBackend, ChunkCallback
from audio2text.realtime.models import AudioChannel, AudioDeviceInfo
from audio2text.realtime.windows_capture import SoundDeviceMicCapture

_MACOS_VIRTUAL_AUDIO_HINTS: tuple[str, ...] = (
    "blackhole",
    "loopback",
    "soundflower",
    "vb-cable",
    "aggregate",
)


class MacOSLoopbackCapture(AudioCaptureBackend):
    """System audio loopback capture backend for macOS using virtual audio devices."""

    def __init__(
        self,
        *,
        device: int | str | None = None,
        sample_rate: int = 16000,
        block_duration_seconds: float = 0.25,
        channel: AudioChannel = "remote",
    ) -> None:
        self._device = device
        self._sample_rate = sample_rate
        self._block_duration = block_duration_seconds
        self._channel: AudioChannel = channel
        self._inner: SoundDeviceMicCapture | None = None

    @property
    def is_running(self) -> bool:
        return self._inner is not None and self._inner.is_running

    def list_devices(self) -> list[AudioDeviceInfo]:
        base = SoundDeviceMicCapture(sample_rate=self._sample_rate)
        devices: list[AudioDeviceInfo] = []
        for dev in base.list_devices():
            lower_name = dev.name.lower()
            if any(hint in lower_name for hint in _MACOS_VIRTUAL_AUDIO_HINTS):
                devices.append(
                    AudioDeviceInfo(
                        id=dev.id,
                        name=dev.name,
                        channels=dev.channels,
                        sample_rate=dev.sample_rate,
                        is_loopback=True,
                        is_default=dev.is_default,
                        backend="macos-virtual-audio",
                    )
                )
        return devices

    def start(self, callback: ChunkCallback) -> None:
        target_device: int | str | None = self._device
        if target_device is None:
            virtual_devices = self.list_devices()
            if not virtual_devices:
                raise AudioCaptureError(
                    "To capture system audio on macOS, install a virtual audio driver such as "
                    "BlackHole (`brew install blackhole-2ch`) or pass a virtual input device."
                )
            target_device = int(virtual_devices[0].id)

        self._inner = SoundDeviceMicCapture(
            device=target_device,
            sample_rate=self._sample_rate,
            block_duration_seconds=self._block_duration,
            channel=self._channel,
        )
        self._inner.start(callback)

    def stop(self) -> None:
        if self._inner is not None:
            self._inner.stop()
            self._inner = None
