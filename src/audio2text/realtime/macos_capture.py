"""macOS 전용 실시간 오디오 캡처 어댑터.

- 마이크 입력(channel="me"): sounddevice 기본 캡처
- 시스템 오디오 캡처(channel="remote"): BlackHole / Loopback 등 가상 오디오 입력 장치를
  자동 탐색해 캡처하며, 미설치 시 명확한 안내 오류를 발생시킵니다.
"""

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
    """macOS 가상 오디오 드라이버(BlackHole 등) 기반 시스템 오디오 캡처 백엔드."""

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
                    "macOS에서 시스템 오디오를 캡처하려면 BlackHole 같은 가상 오디오 드라이버를 "
                    "설치하거나 --device 옵션으로 가상 입력 장치를 지정하세요."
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
