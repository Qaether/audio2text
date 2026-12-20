"""독립 실시간 오디오 캡처 · VAD · 스트리밍 STT 모듈 (Phase 2)."""

from audio2text.realtime.base import (
    AudioCaptureBackend,
    DualChannelCapture,
    SyntheticCaptureBackend,
)
from audio2text.realtime.factory import CaptureSource, create_capture_backend, list_capture_devices
from audio2text.realtime.macos_capture import MacOSLoopbackCapture
from audio2text.realtime.models import AudioChannel, AudioDeviceInfo, RealtimeAudioChunk, RealtimeTranscriptEvent
from audio2text.realtime.stream import RealtimeTranscriber
from audio2text.realtime.vad import EnergyVAD
from audio2text.realtime.windows_capture import SoundDeviceMicCapture, WindowsWASAPILoopbackCapture

__all__ = [
    "AudioCaptureBackend",
    "AudioChannel",
    "AudioDeviceInfo",
    "CaptureSource",
    "DualChannelCapture",
    "EnergyVAD",
    "MacOSLoopbackCapture",
    "RealtimeAudioChunk",
    "RealtimeTranscriber",
    "RealtimeTranscriptEvent",
    "SoundDeviceMicCapture",
    "SyntheticCaptureBackend",
    "WindowsWASAPILoopbackCapture",
    "create_capture_backend",
    "list_capture_devices",
]
