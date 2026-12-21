"""Standalone real-time audio capture, neural/energy VAD, and streaming STT module."""

from audio2text.realtime.base import (
    AudioCaptureBackend,
    DualChannelCapture,
    SyntheticCaptureBackend,
)
from audio2text.realtime.factory import CaptureSource, create_capture_backend, list_capture_devices
from audio2text.realtime.macos_capture import MacOSLoopbackCapture
from audio2text.realtime.models import AudioChannel, AudioDeviceInfo, RealtimeAudioChunk, RealtimeTranscriptEvent
from audio2text.realtime.openai_realtime import OpenAIRealtimeTranscriber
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
    "OpenAIRealtimeTranscriber",
    "RealtimeAudioChunk",
    "RealtimeTranscriber",
    "RealtimeTranscriptEvent",
    "SoundDeviceMicCapture",
    "SyntheticCaptureBackend",
    "WindowsWASAPILoopbackCapture",
    "create_capture_backend",
    "list_capture_devices",
]
