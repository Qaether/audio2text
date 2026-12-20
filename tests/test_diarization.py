"""Phase 4 offline unit & integration tests for the standalone diarization module."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from audio2text.audio.loader import AudioLoader
from audio2text.diarization import (
    AcousticDiarizer,
    HybridDiarizerProvider,
    PyannoteDiarizer,
    SpeakerTurn,
    align_speakers,
    create_diarizer,
)
from audio2text.exceptions import ConfigError, DiarizationError, ProviderNotAvailableError
from audio2text.history import HistoryStore
from audio2text.models import TranscriptResult, TranscriptSegment
from audio2text.providers.base import STTProvider
from audio2text.settings_store import SettingsStore
from audio2text.web.server import create_app


def _synth_voice(duration_s: float, base_hz: float, sr: int = 16000) -> np.ndarray:
    """Synthesize a harmonic voice-like tone with distinct fundamental & overtones."""
    t = np.linspace(0.0, duration_s, int(sr * duration_s), endpoint=False)
    signal = (
        0.45 * np.sin(2.0 * np.pi * base_hz * t)
        + 0.25 * np.sin(2.0 * np.pi * (base_hz * 2.0) * t)
        + 0.15 * np.sin(2.0 * np.pi * (base_hz * 3.0) * t)
    )
    return signal.astype(np.float32)


def _create_two_speaker_wav(path: Path, sr: int = 16000) -> list[TranscriptSegment]:
    """Build a 4-turn alternating two-speaker WAV (A -> B -> A -> B)."""
    silence = np.zeros(int(sr * 0.5), dtype=np.float32)
    spk_a = _synth_voice(1.2, base_hz=135.0, sr=sr)
    spk_b = _synth_voice(1.2, base_hz=350.0, sr=sr)

    audio = np.concatenate([spk_a, silence, spk_b, silence, spk_a, silence, spk_b])
    AudioLoader.write_wav(audio, path, sample_rate=sr)

    return [
        TranscriptSegment(start=0.0, end=1.2, text="Hello everyone, let's begin.", language="en"),
        TranscriptSegment(start=1.7, end=2.9, text="Thanks, I have the Q4 numbers.", language="en"),
        TranscriptSegment(start=3.4, end=4.6, text="Great, please walk us through them.", language="en"),
        TranscriptSegment(start=5.1, end=6.3, text="Revenue grew twenty percent.", language="en"),
    ]


def test_acoustic_diarizer_separates_two_distinct_voices(tmp_path: Path) -> None:
    wav_path = tmp_path / "two_speakers.wav"
    segments = _create_two_speaker_wav(wav_path)
    transcript = TranscriptResult(
        text=" ".join(s.text for s in segments),
        segments=segments,
        language="en",
        duration=6.3,
        provider="mock",
        model="mock",
    )

    diarizer = AcousticDiarizer()
    assert diarizer.is_available() is True

    # Explicit num_speakers=2
    annotated, result = diarizer.diarize_transcript(wav_path, transcript, num_speakers=2)
    assert result.num_speakers == 2
    assert len(annotated.segments) == 4
    speakers = [seg.speaker for seg in annotated.segments]
    assert speakers[0] == "Speaker 1"
    assert speakers[1] == "Speaker 2"
    assert speakers[2] == "Speaker 1"
    assert speakers[3] == "Speaker 2"
    # Original transcript must remain unmutated
    assert all(seg.speaker is None for seg in transcript.segments)

    # Auto-detection without segments (energy-based speech windows)
    auto_res = diarizer.diarize_file(wav_path, min_speakers=1, max_speakers=4)
    assert auto_res.num_speakers == 2
    assert len(auto_res.turns) == 4


def test_align_speakers_overlap_and_nearest_fallback() -> None:
    transcript = TranscriptResult(
        text="One. Two.",
        segments=[
            TranscriptSegment(start=0.0, end=2.0, text="One."),
            TranscriptSegment(start=4.0, end=5.0, text="Two."),
        ],
        language="en",
        duration=5.0,
    )
    turns = [
        SpeakerTurn(start=0.0, end=1.8, speaker="Speaker 1"),
        SpeakerTurn(start=2.5, end=3.5, speaker="Speaker 2"),
    ]
    annotated = align_speakers(transcript, turns, fallback_nearest=True)
    assert annotated.segments[0].speaker == "Speaker 1"
    assert annotated.segments[1].speaker == "Speaker 2"


def test_pyannote_diarizer_with_mock_pipeline_and_unavailable_guard(tmp_path: Path) -> None:
    wav_path = tmp_path / "sample.wav"
    _create_two_speaker_wav(wav_path)

    # Without token or injected pipeline, is_available is False and diarize_file raises
    unavail = PyannoteDiarizer(hf_token=None)
    assert unavail.is_available() is False
    with pytest.raises(ProviderNotAvailableError):
        unavail.diarize_file(wav_path)

    # With injected mock pyannote pipeline
    @dataclass
    class _FakeSeg:
        start: float
        end: float

    class _FakeAnnotation:
        def itertracks(self, yield_label: bool = True):
            del yield_label
            return [
                (_FakeSeg(0.0, 1.2), None, "SPEAKER_01"),
                (_FakeSeg(1.7, 2.9), None, "SPEAKER_00"),
                (_FakeSeg(3.4, 4.6), None, "SPEAKER_01"),
            ]

    mock_dia = PyannoteDiarizer(pipeline=lambda path, **kw: _FakeAnnotation())
    assert mock_dia.is_available() is True
    res = mock_dia.diarize_file(wav_path, num_speakers=2)
    assert res.num_speakers == 2
    # Canonicalized chronologically: SPEAKER_01 appeared first -> Speaker 1
    assert [t.speaker for t in res.turns] == ["Speaker 1", "Speaker 2", "Speaker 1"]


def test_hybrid_diarizer_falls_back_to_acoustic_and_validates_errors(tmp_path: Path) -> None:
    wav_path = tmp_path / "two_speakers.wav"
    segments = _create_two_speaker_wav(wav_path)

    notices: list[str] = []
    hybrid = create_diarizer(
        mode="auto",
        env_dir=tmp_path,
        hf_token="",
        on_fallback=lambda reason, _: notices.append(reason),
    )
    assert isinstance(hybrid, HybridDiarizerProvider)
    res = hybrid.diarize_file(wav_path, num_speakers=2, segments=segments)
    assert res.provider == "local:acoustic"
    assert res.num_speakers == 2
    assert len(notices) == 1

    with pytest.raises(ConfigError):
        create_diarizer(mode="invalid")

    with pytest.raises(DiarizationError):
        AcousticDiarizer().diarize_file(tmp_path / "missing.wav")

    with pytest.raises(DiarizationError):
        AcousticDiarizer().diarize_file(wav_path, num_speakers=0)


def test_web_transcribe_api_with_diarization(tmp_path: Path) -> None:
    wav_path = tmp_path / "meeting.wav"
    segments = _create_two_speaker_wav(wav_path)

    class _MockSTT(STTProvider):
        @property
        def name(self) -> str:
            return "mock:stt"

        @property
        def model_name(self) -> str:
            return "mock"

        def is_available(self) -> bool:
            return True

        def transcribe_file(self, audio_path: str | Path, *, language: str = "auto", prompt: str | None = None):
            return TranscriptResult(
                text=" ".join(s.text for s in segments),
                segments=segments,
                language="en",
                duration=6.3,
                provider=self.name,
                model=self.model_name,
                source_path=str(audio_path),
            )

        def transcribe_pcm(self, samples: np.ndarray, sample_rate: int = 16000, *, language: str = "auto", prompt: str | None = None):
            raise NotImplementedError

    store = SettingsStore(storage_path=tmp_path / "settings.json", env_dir=tmp_path)
    app = create_app(
        settings_store=store,
        history_store=HistoryStore(storage_dir=tmp_path / "history"),
        stt_factory=lambda cfg, cb: _MockSTT(),
        diarizer_factory=lambda **kw: AcousticDiarizer(),
    )

    with TestClient(app) as client:
        with wav_path.open("rb") as f:
            resp = client.post(
                "/api/transcribe",
                files={"file": ("meeting.wav", f, "audio/wav")},
                data={
                    "mode": "local",
                    "language": "en",
                    "diarize": "true",
                    "num_speakers": "2",
                },
            )
    assert resp.status_code == 200
    body = resp.json()
    assert body["diarization"] is not None
    assert body["diarization"]["num_speakers"] == 2
    spk_labels = [seg["speaker"] for seg in body["transcript"]["segments"]]
    assert spk_labels == ["Speaker 1", "Speaker 2", "Speaker 1", "Speaker 2"]
    assert "[Speaker 1]" in body["exports"]["txt"]
    assert "[Speaker 2]" in body["exports"]["txt"]
