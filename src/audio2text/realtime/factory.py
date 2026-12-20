"""OS별 실시간 오디오 캡처 백엔드 팩토리 모듈."""

from __future__ import annotations

import sys
from typing import Literal

from audio2text.exceptions import AudioCaptureError
from audio2text.realtime.base import AudioCaptureBackend, DualChannelCapture
from audio2text.realtime.macos_capture import MacOSLoopbackCapture
from audio2text.realtime.models import AudioDeviceInfo
from audio2text.realtime.windows_capture import (
    SoundDeviceMicCapture,
    WindowsWASAPILoopbackCapture,
)

CaptureSource = Literal["mic", "loopback", "both"]


def create_capture_backend(
    source: CaptureSource = "mic",
    *,
    mic_device: int | str | None = None,
    loopback_device: int | str | None = None,
    sample_rate: int = 16000,
    platform_name: str | None = None,
) -> AudioCaptureBackend:
    """현재 OS에 맞는 오디오 캡처 백엔드를 생성합니다."""
    plat = (platform_name or sys.platform).lower()

    if source not in {"mic", "loopback", "both"}:
        raise AudioCaptureError(f"지원하지 않는 캡처 소스입니다: '{source}' (허용: mic, loopback, both)")

    def _build_mic() -> AudioCaptureBackend:
        return SoundDeviceMicCapture(device=mic_device, sample_rate=sample_rate, channel="me")

    def _build_loopback() -> AudioCaptureBackend:
        if plat.startswith("win"):
            return WindowsWASAPILoopbackCapture(device=loopback_device, channel="remote")
        if plat == "darwin":
            return MacOSLoopbackCapture(
                device=loopback_device,
                sample_rate=sample_rate,
                channel="remote",
            )
        raise AudioCaptureError(
            f"현재 플랫폼('{plat}')에서는 시스템 오디오 루프백 자동 캡처를 지원하지 않습니다. "
            "마이크 소스('mic') 또는 가상 입력 장치를 지정해 사용하세요."
        )

    if source == "mic":
        return _build_mic()
    if source == "loopback":
        return _build_loopback()
    return DualChannelCapture([_build_mic(), _build_loopback()])


def list_capture_devices(platform_name: str | None = None) -> list[AudioDeviceInfo]:
    """현재 OS에서 사용 가능한 마이크 및 시스템 루프백 장치 목록을 반환합니다."""
    plat = (platform_name or sys.platform).lower()
    devices: list[AudioDeviceInfo] = []

    try:
        devices.extend(SoundDeviceMicCapture().list_devices())
    except AudioCaptureError:
        pass

    try:
        if plat.startswith("win"):
            devices.extend(WindowsWASAPILoopbackCapture().list_devices())
        elif plat == "darwin":
            devices.extend(MacOSLoopbackCapture().list_devices())
    except AudioCaptureError:
        pass

    return devices
