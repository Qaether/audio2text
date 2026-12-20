"""OS-isolated factory for real-time audio capture backends."""

from __future__ import annotations

import logging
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

logger = logging.getLogger(__name__)
CaptureSource = Literal["mic", "loopback", "both"]


def create_capture_backend(
    source: CaptureSource = "mic",
    *,
    mic_device: int | str | None = None,
    loopback_device: int | str | None = None,
    sample_rate: int = 16000,
    platform_name: str | None = None,
) -> AudioCaptureBackend:
    """Create the appropriate audio capture backend for the current platform."""
    plat = (platform_name or sys.platform).lower()

    if source not in {"mic", "loopback", "both"}:
        raise AudioCaptureError(f"Unsupported capture source: '{source}' (allowed: mic, loopback, both)")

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
            f"Automatic system loopback capture is not supported on '{plat}'. "
            "Use 'mic' or specify a virtual audio input device."
        )

    if source == "mic":
        return _build_mic()
    if source == "loopback":
        return _build_loopback()
    return DualChannelCapture([_build_mic(), _build_loopback()])


def list_capture_devices(platform_name: str | None = None) -> list[AudioDeviceInfo]:
    """List available microphone and system loopback devices on the current OS."""
    plat = (platform_name or sys.platform).lower()
    devices: list[AudioDeviceInfo] = []

    try:
        devices.extend(SoundDeviceMicCapture().list_devices())
    except AudioCaptureError as exc:
        logger.debug("Microphone device discovery skipped: %s", exc)

    try:
        if plat.startswith("win"):
            devices.extend(WindowsWASAPILoopbackCapture().list_devices())
        elif plat == "darwin":
            devices.extend(MacOSLoopbackCapture().list_devices())
    except AudioCaptureError as exc:
        logger.debug("Loopback device discovery skipped: %s", exc)

    return devices
