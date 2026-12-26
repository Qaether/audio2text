"""Phase 5 offline unit & integration tests for the standalone meeting history module."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from audio2text.audio.loader import AudioLoader
from audio2text.diarization import AcousticDiarizer
from audio2text.exceptions import HistoryError
from audio2text.history import HistoryStore, MeetingRecord
from audio2text.models import TranscriptResult, TranscriptSegment
from audio2text.providers.base import STTProvider
from audio2text.settings_store import SettingsStore
from audio2text.web.server import create_app


def _sample_record(title: str = "Weekly Sync", rec_id: str = "rec_sync_01") -> MeetingRecord:
    tr = TranscriptResult(
        text="We decided to launch next week. I will send the deck.",
        segments=[
            TranscriptSegment(
                start=0.0,
                end=2.5,
                text="We decided to launch next week.",
                language="en",
                speaker="Speaker 1",
            ),
            TranscriptSegment(
                start=3.0,
                end=5.0,
                text="I will send the deck.",
                language="en",
                speaker="Speaker 2",
            ),
        ],
        language="en",
        duration=5.0,
        provider="mock",
        model="mock",
    )
    return MeetingRecord(
        id=rec_id,
        title=title,
        source_type="file",
        source_name="weekly.wav",
        language="en",
        target_language="ko",
        transcript=tr.to_dict(),
        translations=[
            {
                "segment": tr.segments[0].to_dict(),
                "translated_text": "다음 주에 출시하기로 결정했습니다.",
            },
            {
                "segment": tr.segments[1].to_dict(),
                "translated_text": "발표 자료를 보내드리겠습니다.",
            },
        ],
        memo={"title": title, "summary": "Launch decision confirmed.", "markdown": f"# {title}\n"},
    )


def test_history_store_crud_search_and_speaker_rename(tmp_path: Path) -> None:
    store = HistoryStore(storage_dir=tmp_path / "history")
    assert store.list_summaries() == []

    rec1 = store.save(_sample_record("Q4 Product Review", "rec_01"))
    rec2 = store.save(_sample_record("Design Standup", "rec_02"))

    # List & keyword search
    all_items = store.list_summaries()
    assert len(all_items) == 2
    filtered = store.list_summaries(query="Product")
    assert [item.id for item in filtered] == [rec1.id]

    # Rename speakers updates transcript segments, translations, and TXT/SRT exports
    updated = store.rename_speakers(rec1.id, {"Speaker 1": "Alice", "Speaker 2": "Bob"})
    assert updated.speakers == ["Alice", "Bob"]
    assert updated.transcript["segments"][0]["speaker"] == "Alice"
    assert updated.translations[1]["segment"]["speaker"] == "Bob"
    assert "[Alice]" in (updated.exports.get("txt") or "")
    assert "[Bob]" in (updated.exports.get("txt") or "")

    # Persisted on disk
    reloaded = store.get(rec1.id)
    assert reloaded.speakers == ["Alice", "Bob"]

    # Rename title
    renamed_title = store.rename_title(rec1.id, "Q4 Product Launch Review")
    assert renamed_title.title == "Q4 Product Launch Review"
    assert store.get(rec1.id).title == "Q4 Product Launch Review"
    with pytest.raises(HistoryError):
        store.rename_title(rec1.id, "   ")

    # Delete & clear_all
    store.delete(rec2.id)
    assert [item.id for item in store.list_summaries()] == [rec1.id]
    assert store.clear_all() == 1
    assert store.list_summaries() == []

    # Error handling: path traversal and missing record
    with pytest.raises(HistoryError):
        store.get("../secret")
    with pytest.raises(HistoryError):
        store.get("nonexistent_id")
    with pytest.raises(HistoryError):
        store.rename_speakers(rec1.id, {})


def test_web_history_autosave_rename_and_delete_flow(tmp_path: Path) -> None:
    wav_path = tmp_path / "call.wav"
    sr = 16000
    t = np.linspace(0.0, 1.0, sr, endpoint=False)
    a = (0.4 * np.sin(2.0 * np.pi * 140.0 * t)).astype(np.float32)
    b = (0.4 * np.sin(2.0 * np.pi * 360.0 * t)).astype(np.float32)
    AudioLoader.write_wav(np.concatenate([a, np.zeros(4000, dtype=np.float32), b]), wav_path, sample_rate=sr)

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
                text="Hello team. Ready to start.",
                segments=[
                    TranscriptSegment(start=0.0, end=1.0, text="Hello team.", language="en"),
                    TranscriptSegment(start=1.25, end=2.25, text="Ready to start.", language="en"),
                ],
                language="en",
                duration=2.25,
                provider=self.name,
                model=self.model_name,
                source_path=str(audio_path),
            )

        def transcribe_pcm(self, samples: np.ndarray, sample_rate: int = 16000, *, language: str = "auto", prompt: str | None = None):
            raise NotImplementedError

    app = create_app(
        settings_store=SettingsStore(storage_path=tmp_path / "settings.json", env_dir=tmp_path),
        history_store=HistoryStore(storage_dir=tmp_path / "history"),
        stt_factory=lambda cfg: _MockSTT(),
        diarizer_factory=lambda **kw: AcousticDiarizer(),
    )

    with TestClient(app) as client:
        with wav_path.open("rb") as f:
            up = client.post(
                "/api/transcribe",
                files={"file": ("call.wav", f, "audio/wav")},
                data={"mode": "local", "language": "en", "diarize": "true", "num_speakers": "2", "title": "Sprint Kickoff"},
            )
        assert up.status_code == 200
        history_id = up.json()["history_id"]
        assert history_id

        # Search saved history
        listed = client.get("/api/history?q=Kickoff").json()
        assert len(listed["items"]) == 1
        assert listed["items"][0]["id"] == history_id

        # Rename speakers via PATCH
        renamed = client.patch(
            f"/api/history/{history_id}/speakers",
            json={"mapping": {"Speaker 1": "Minji", "Speaker 2": "David"}},
        )
        assert renamed.status_code == 200
        assert renamed.json()["speakers"] == ["Minji", "David"]
        assert "[Minji]" in renamed.json()["exports"]["txt"]

        # Rename title via PATCH
        title_resp = client.patch(
            f"/api/history/{history_id}/title",
            json={"title": "Q4 Sprint Kickoff"},
        )
        assert title_resp.status_code == 200
        assert title_resp.json()["title"] == "Q4 Sprint Kickoff"

        # Clear all via DELETE /api/history
        cleared = client.delete("/api/history")
        assert cleared.status_code == 200
        assert cleared.json()["deleted_count"] == 1
        assert client.get(f"/api/history/{history_id}").status_code == 404
