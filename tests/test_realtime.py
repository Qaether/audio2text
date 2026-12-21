"""Phase 2 실시간 오디오 캡처, VAD, OS 팩토리 및 스트리밍 STT 단위 테스트."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from audio2text.audio.loader import AudioLoader
from audio2text.exceptions import AudioCaptureError
from audio2text.models import TranscriptResult, TranscriptSegment
from audio2text.providers.base import STTProvider
from audio2text.realtime.base import DualChannelCapture, SyntheticCaptureBackend
from audio2text.realtime.factory import create_capture_backend
from audio2text.realtime.macos_capture import MacOSLoopbackCapture
from audio2text.realtime.models import RealtimeAudioChunk, RealtimeTranscriptEvent
from audio2text.realtime.stream import RealtimeTranscriber
from audio2text.realtime.vad import EnergyVAD
from audio2text.realtime.windows_capture import SoundDeviceMicCapture, WindowsWASAPILoopbackCapture


class _MockStreamingSTT(STTProvider):
    @property
    def name(self) -> str:
        return "mock:stt"

    @property
    def model_name(self) -> str:
        return "mock-v1"

    def is_available(self) -> bool:
        return True

    def transcribe_file(
        self,
        audio_path: str | Path,
        *,
        language: str = "auto",
        prompt: str | None = None,
    ) -> TranscriptResult:
        return TranscriptResult(
            text="file text",
            segments=[TranscriptSegment(start=0.0, end=0.5, text="file text", language="en")],
            language="en",
            duration=0.5,
            provider=self.name,
            model=self.model_name,
        )

    def transcribe_pcm(
        self,
        samples: np.ndarray,
        sample_rate: int = 16000,
        *,
        language: str = "auto",
        prompt: str | None = None,
    ) -> TranscriptResult:
        dur = round(float(samples.size) / float(sample_rate), 3)
        return TranscriptResult(
            text="Live utterance",
            segments=[TranscriptSegment(start=0.0, end=dur, text="Live utterance", language="en")],
            language="en",
            duration=dur,
            provider=self.name,
            model=self.model_name,
        )


def test_energy_vad_detects_speech_and_emits_on_silence() -> None:
    sr = 16000
    vad = EnergyVAD(
        sample_rate=sr,
        energy_threshold=0.02,
        min_speech_seconds=0.2,
        silence_duration_seconds=0.4,
        max_utterance_seconds=5.0,
    )
    silence = np.zeros(int(sr * 0.2), dtype=np.float32)
    speech = (0.3 * np.sin(2 * np.pi * 440.0 * np.linspace(0, 0.2, int(sr * 0.2)))).astype(np.float32)

    assert vad.push(silence) is None
    assert vad.push(speech) is None
    assert vad.push(speech) is None
    # 무음 0.2s -> 아직 미방출
    assert vad.push(silence) is None
    # 무음 누적 0.4s -> 완성 발화 방출
    emitted = vad.push(silence)
    assert emitted is not None
    assert emitted.size == int(sr * 0.8)


def test_realtime_transcriber_dual_channel_tags_speakers() -> None:
    sr = 16000
    speech = (0.3 * np.sin(2 * np.pi * 440.0 * np.linspace(0, 0.25, int(sr * 0.25)))).astype(np.float32)
    silence = np.zeros(int(sr * 0.25), dtype=np.float32)

    me_backend = SyntheticCaptureBackend(
        chunks=[
            RealtimeAudioChunk(samples=speech, sample_rate=sr, timestamp=0.0, channel="me"),
            RealtimeAudioChunk(samples=speech, sample_rate=sr, timestamp=0.25, channel="me"),
            RealtimeAudioChunk(samples=silence, sample_rate=sr, timestamp=0.5, channel="me"),
            RealtimeAudioChunk(samples=silence, sample_rate=sr, timestamp=0.75, channel="me"),
        ],
        channel="me",
    )
    remote_backend = SyntheticCaptureBackend(
        chunks=[
            RealtimeAudioChunk(samples=speech, sample_rate=sr, timestamp=1.0, channel="remote"),
            RealtimeAudioChunk(samples=speech, sample_rate=sr, timestamp=1.25, channel="remote"),
            RealtimeAudioChunk(samples=silence, sample_rate=sr, timestamp=1.5, channel="remote"),
            RealtimeAudioChunk(samples=silence, sample_rate=sr, timestamp=1.75, channel="remote"),
        ],
        channel="remote",
    )
    dual = DualChannelCapture([me_backend, remote_backend])

    events: list[RealtimeTranscriptEvent] = []
    streamer = RealtimeTranscriber(
        dual,
        _MockStreamingSTT(),
        language="en",
        vad_min_speech_seconds=0.2,
        vad_silence_seconds=0.4,
        on_segment=events.append,
    )
    streamer.start()
    me_backend.join(timeout=3.0)
    remote_backend.join(timeout=3.0)
    final_result = streamer.stop()

    assert len(events) == 2
    assert {e.channel for e in events} == {"me", "remote"}
    assert {seg.speaker for seg in final_result.segments} == {"me", "remote"}
    assert final_result.language == "en"


def test_synthetic_backend_from_audio_file(tmp_path: Path) -> None:
    sr = 16000
    wav_path = tmp_path / "replay.wav"
    tone = (0.3 * np.sin(2 * np.pi * 300.0 * np.linspace(0, 0.5, int(sr * 0.5)))).astype(np.float32)
    AudioLoader.write_wav(tone, wav_path, sample_rate=sr)

    backend = SyntheticCaptureBackend.from_audio_file(wav_path, frame_duration_seconds=0.25)
    received: list[RealtimeAudioChunk] = []
    backend.start(received.append)
    backend.join(timeout=2.0)
    backend.stop()
    assert len(received) == 2


def test_capture_factory_os_isolation() -> None:
    assert isinstance(create_capture_backend("mic", platform_name="win32"), SoundDeviceMicCapture)
    assert isinstance(
        create_capture_backend("loopback", platform_name="win32"),
        WindowsWASAPILoopbackCapture,
    )
    assert isinstance(
        create_capture_backend("loopback", platform_name="darwin"),
        MacOSLoopbackCapture,
    )


def test_remote_low_volume_loopback_triggers_vad_and_agc() -> None:
    sr = 16000
    # Simulate 10% Windows speaker volume: peak=0.002 (RMS ~0.0014)
    quiet_speech = (0.002 * np.sin(2 * np.pi * 440.0 * np.linspace(0, 0.25, int(sr * 0.25)))).astype(np.float32)
    silence = np.zeros(int(sr * 0.25), dtype=np.float32)

    received_peaks: list[float] = []

    class _PeakCheckingSTT(_MockStreamingSTT):
        def transcribe_pcm(self, samples, sample_rate=16000, *, language="auto", prompt=None):
            received_peaks.append(float(np.max(np.abs(samples))))
            return super().transcribe_pcm(samples, sample_rate=sample_rate, language=language, prompt=prompt)

    backend = SyntheticCaptureBackend(
        chunks=[
            RealtimeAudioChunk(samples=quiet_speech, sample_rate=sr, timestamp=0.0, channel="remote"),
            RealtimeAudioChunk(samples=quiet_speech, sample_rate=sr, timestamp=0.25, channel="remote"),
            RealtimeAudioChunk(samples=silence, sample_rate=sr, timestamp=0.5, channel="remote"),
            RealtimeAudioChunk(samples=silence, sample_rate=sr, timestamp=0.75, channel="remote"),
        ],
        channel="remote",
    )
    events: list[RealtimeTranscriptEvent] = []
    streamer = RealtimeTranscriber(
        backend,
        _PeakCheckingSTT(),
        language="ko",
        vad_min_speech_seconds=0.2,
        vad_silence_seconds=0.4,
        on_segment=events.append,
    )
    streamer.start()
    backend.join(timeout=3.0)
    streamer.stop()

    assert len(events) == 1
    assert len(received_peaks) == 1
    # AGC boosted 0.002 peak by 60x -> 0.12 (clearly audible for Whisper/OpenAI STT)
    assert received_peaks[0] >= 0.10


def test_vad_pre_roll_and_forced_split_overlap_prevent_dropped_words() -> None:
    sr = 16000
    vad = EnergyVAD(
        sample_rate=sr,
        energy_threshold=0.02,
        min_speech_seconds=0.2,
        silence_duration_seconds=0.4,
        max_utterance_seconds=1.0,
        pre_roll_seconds=0.2,
        overlap_seconds=0.3,
    )
    silence = np.zeros(int(sr * 0.2), dtype=np.float32)
    speech = (0.3 * np.sin(2 * np.pi * 440.0 * np.linspace(0, 0.2, int(sr * 0.2)))).astype(np.float32)

    # Pre-roll silence frame before speech
    assert vad.push(silence) is None
    # 4 speech frames (0.8s) + 0.2s pre-roll = 1.0s -> triggers forced max_utterance_seconds split
    assert vad.push(speech) is None
    assert vad.push(speech) is None
    assert vad.push(speech) is None
    emitted1 = vad.push(speech)
    assert emitted1 is not None
    assert emitted1.size == int(sr * 1.0)

    # Overlap tail (0.3s) is retained in buffer, so flushing immediately emits the retained tail
    emitted2 = vad.flush()
    assert emitted2 is not None
    assert emitted2.size == int(sr * 0.3)
    assert isinstance(create_capture_backend("both", platform_name="win32"), DualChannelCapture)

    with pytest.raises(AudioCaptureError):
        create_capture_backend("loopback", platform_name="linux")
    with pytest.raises(AudioCaptureError):
        create_capture_backend("invalid")  # type: ignore[arg-type]
