"""Phase 3 로컬 웹 UI (REST + WebSocket) 및 임베디드 데스크톱 서버 통합 테스트."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from fastapi.testclient import TestClient

from audio2text.audio.loader import AudioLoader
from audio2text.desktop.launcher import EmbeddedWebServer, find_free_port
from audio2text.history import HistoryStore
from audio2text.models import TranscriptResult, TranscriptSegment
from audio2text.providers.base import STTProvider
from audio2text.realtime.base import SyntheticCaptureBackend
from audio2text.realtime.models import RealtimeAudioChunk
from audio2text.settings_store import SettingsStore
from audio2text.summarizer.base import SummarizerProvider
from audio2text.summarizer.models import ActionItem, MeetingMemo
from audio2text.translator.base import TranslationProvider
from audio2text.translator.models import TranslationResult
from audio2text.web.server import create_app


class _FakeSummarizer(SummarizerProvider):
    @property
    def name(self) -> str:
        return "mock:summarizer"

    @property
    def model_name(self) -> str:
        return "mock-sum"

    def is_available(self) -> bool:
        return True

    def summarize(
        self,
        transcript: TranscriptResult,
        *,
        target_language: str = "ko",
        title: str | None = None,
        translated_segments: Any = None,
        template: str = "standard",
    ) -> MeetingMemo:
        del translated_segments
        return MeetingMemo(
            title=title or "Meeting Notes",
            summary="Mock meeting summary.",
            key_points=["Key point 1"],
            decisions=["Launch next Friday"],
            action_items=[ActionItem(task="Prepare report", owner="me", due="Friday")],
            language=target_language,
            provider=self.name,
            model=self.model_name,
            template=template,
        )


class _FakeSTT(STTProvider):
    @property
    def name(self) -> str:
        return "mock:stt"

    @property
    def model_name(self) -> str:
        return "mock-tiny"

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
            text="We decided to launch next Friday. I will prepare the report.",
            segments=[
                TranscriptSegment(
                    start=0.0,
                    end=2.0,
                    text="We decided to launch next Friday.",
                    language="en",
                ),
                TranscriptSegment(
                    start=2.2,
                    end=4.0,
                    text="I will prepare the report.",
                    language="en",
                ),
            ],
            language="en",
            duration=4.0,
            provider=self.name,
            model=self.model_name,
            source_path=str(audio_path),
        )

    def transcribe_pcm(
        self,
        samples: np.ndarray,
        sample_rate: int = 16000,
        *,
        language: str = "auto",
        prompt: str | None = None,
    ) -> TranscriptResult:
        return TranscriptResult(
            text="We agreed on the timeline.",
            segments=[
                TranscriptSegment(
                    start=0.0,
                    end=1.0,
                    text="We agreed on the timeline.",
                    language="en",
                )
            ],
            language="en",
            duration=1.0,
            provider=self.name,
            model=self.model_name,
        )


class _FakeTranslator(TranslationProvider):
    @property
    def name(self) -> str:
        return "mock:translator"

    @property
    def model_name(self) -> str:
        return "mock-tr"

    def is_available(self) -> bool:
        return True

    def translate_text(
        self,
        text: str,
        *,
        target_language: str = "ko",
        source_language: str = "auto",
    ) -> TranslationResult:
        return TranslationResult(
            source_text=text,
            translated_text=f"[KO] {text}",
            source_language=source_language,
            target_language=target_language,
            provider=self.name,
            model=self.model_name,
        )


def _build_test_app(tmp_path: Path | None = None) -> Any:
    sr = 16000
    speech = (0.35 * np.sin(2 * np.pi * 440.0 * np.linspace(0, 0.25, int(sr * 0.25)))).astype(np.float32)
    silence = np.zeros(int(sr * 0.25), dtype=np.float32)

    def _capture_factory(source: str, **kwargs: Any) -> SyntheticCaptureBackend:
        return SyntheticCaptureBackend(
            chunks=[
                RealtimeAudioChunk(samples=speech, sample_rate=sr, timestamp=0.0, channel="remote"),
                RealtimeAudioChunk(samples=speech, sample_rate=sr, timestamp=0.25, channel="remote"),
                RealtimeAudioChunk(samples=silence, sample_rate=sr, timestamp=0.5, channel="remote"),
                RealtimeAudioChunk(samples=silence, sample_rate=sr, timestamp=0.75, channel="remote"),
                RealtimeAudioChunk(samples=silence, sample_rate=sr, timestamp=1.0, channel="remote"),
                RealtimeAudioChunk(samples=silence, sample_rate=sr, timestamp=1.25, channel="remote"),
            ],
            channel="remote",
            interval_seconds=0.02,
        )

    store = SettingsStore(storage_path=tmp_path / "settings.json", env_dir=tmp_path) if tmp_path else None
    hist = HistoryStore(storage_dir=tmp_path / "history") if tmp_path else None
    return create_app(
        settings_store=store,
        history_store=hist,
        stt_factory=lambda cfg: _FakeSTT(),
        translator_factory=lambda **kwargs: _FakeTranslator(),
        summarizer_factory=lambda **kwargs: _FakeSummarizer(),
        capture_factory=_capture_factory,
    )


def test_web_ui_static_health_and_file_pipeline(tmp_path: Path) -> None:
    app = _build_test_app(tmp_path)
    wav_path = tmp_path / "meeting.wav"
    AudioLoader.write_wav(np.zeros(8000, dtype=np.float32), wav_path, sample_rate=16000)

    with TestClient(app) as client:
        index_resp = client.get("/")
        assert index_resp.status_code == 200
        assert "audio2text" in index_resp.text
        assert "audioMeterWrap" in index_resp.text
        assert "liveNoteTemplate" in index_resp.text
        assert "jumpLatestBtn" in index_resp.text
        assert ">Save</button>" in index_resp.text
        assert "Save .md" not in index_resp.text

        assert client.get("/static/styles.css").status_code == 200
        assert client.get("/static/app.js").status_code == 200
        assert client.get("/static/icon.png").status_code == 200
        assert client.get("/static/icon.ico").status_code == 200

        from audio2text.desktop.launcher import resolve_app_icon_path

        icon_path = resolve_app_icon_path()
        assert icon_path is not None and icon_path.is_file()

        health = client.get("/api/health").json()
        assert health["status"] == "ok"
        assert health["source_language_presets"] == ["en", "ko", "ja", "zh", "fr", "es", "de"]
        assert health["target_language_presets"] == ["ko", "en", "zh", "ja", "fr", "es", "de"]
        assert health["target_language_default"] == "ko"
        assert [t["id"] for t in health["note_templates"]] == [
            "standard",
            "daily_standup",
            "project_sync",
            "client_call",
            "lecture",
        ]

        # 파일 업로드 -> STT + 번역 + 미팅 메모 통합 API 검증
        with wav_path.open("rb") as f:
            upload_resp = client.post(
                "/api/transcribe",
                files={"file": ("meeting.wav", f, "audio/wav")},
                data={
                    "mode": "local",
                    "language": "en",
                    "target_language": "ko",
                    "translate": "true",
                    "summarize": "true",
                    "note_template": "project_sync",
                },
            )
        assert upload_resp.status_code == 200
        body = upload_resp.json()
        assert body["transcript"]["language"] == "en"
        assert len(body["translations"]) == 2
        assert body["translations"][0]["translated_text"].startswith("[KO]")
        assert body["memo"] is not None
        assert body["memo"]["template"] == "project_sync"
        assert "## Decisions" in body["exports"]["markdown"]
        assert "WEBVTT" in body["exports"]["vtt"]

        # 독립 번역 API
        tr_resp = client.post(
            "/api/translate",
            json={"text": "Hello", "source_language": "en", "target_language": "ko"},
        )
        assert tr_resp.status_code == 200
        assert tr_resp.json()["translated_text"] == "[KO] Hello"


        # Settings API (GET / PUT / POST reset) 검증
        get_set = client.get("/api/settings?probe_ollama=false&probe_openai=false")
        assert get_set.status_code == 200
        assert get_set.json()["settings"]["openai_translate_model"] == "gpt-6-luna"

        put_set = client.put(
            "/api/settings",
            json={
                "openai_translate_model": "gpt-5.4-mini",
                "openai_summary_model": "gpt-5.4",
                "target_language": "fr",
                "vad_silence_seconds": 0.35,
            },
        )
        assert put_set.status_code == 200
        assert put_set.json()["settings"]["openai_translate_model"] == "gpt-5.4-mini"
        assert put_set.json()["settings"]["target_language"] == "fr"
        assert put_set.json()["settings"]["vad_silence_seconds"] == 0.35

        reset_set = client.post("/api/settings/reset")
        assert reset_set.status_code == 200
        assert reset_set.json()["settings"]["openai_translate_model"] == "gpt-6-luna"
        assert reset_set.json()["settings"]["target_language"] == "ko"


def test_web_live_meeting_websocket_and_memo(tmp_path: Path) -> None:
    app = _build_test_app(tmp_path)

    with TestClient(app) as client:
        with client.websocket_connect("/ws/meeting") as ws:
            snapshot = ws.receive_json()
            assert snapshot["type"] == "snapshot"
            assert snapshot["data"]["active"] is False

            start_resp = client.post(
                "/api/meeting/start",
                json={
                    "source": "loopback",
                    "language": "en",
                    "target_language": "ko",
                    "mode": "local",
                    "enable_translation": True,
                    "title": "글로벌 제품 회의",
                },
            )
            assert start_resp.status_code == 200
            assert start_resp.json()["active"] is True

            # 합성 캡처 스트림이 완료될 때까지 짧게 대기
            time.sleep(0.35)

            stop_resp = client.post(
                "/api/meeting/stop",
                json={"generate_memo": True, "note_template": "client_call"},
            )
            assert stop_resp.status_code == 200
            stopped_body = stop_resp.json()
            assert stopped_body["active"] is False
            assert len(stopped_body["transcript"]["segments"]) >= 1
            assert stopped_body["memo"] is not None
            assert stopped_body["memo"]["title"] == "글로벌 제품 회의"
            assert stopped_body["memo"]["template"] == "client_call"

            # WebSocket에 세그먼트 및 종료 이벤트가 전달되었는지 확인
            received_types: set[str] = set()
            for _ in range(10):
                msg = ws.receive_json()
                received_types.add(msg["type"])
                if msg["type"] == "stopped":
                    break
            assert "status" in received_types
            assert "segment" in received_types
            assert "translation" in received_types
            assert "stopped" in received_types

            # 회의 종료 후 화면/세션 초기화 API 검증
            reset_resp = client.post("/api/meeting/reset")
            assert reset_resp.status_code == 200
            reset_body = reset_resp.json()
            assert reset_body["entries"] == []
            assert reset_body["memo"] is None
            assert reset_body["transcript"] is None


def test_desktop_embedded_web_server_lifecycle() -> None:
    port = find_free_port()
    assert port > 0
    server = EmbeddedWebServer(host="127.0.0.1", port=port)
    url = server.start(ready_timeout=10.0)
    try:
        resp = httpx.get(f"{url}/api/health", timeout=2.0)
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"
    finally:
        server.stop()


def test_pythonw_headless_stdio_guard(monkeypatch: Any) -> None:
    import sys

    from audio2text.desktop.launcher import _ensure_stdio_streams

    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    _ensure_stdio_streams()
    assert sys.stdout is not None
    assert sys.stderr is not None
    sys.stdout.close()
    sys.stderr.close()


def test_web_cli_and_health_error_handling(tmp_path: Path, capsys: Any) -> None:
    from audio2text.web import cli as web_cli

    # Invalid port returns clean error code 1 instead of unhandled traceback
    assert web_cli.main(["--port", "99999"]) == 1
    assert "[Error]" in capsys.readouterr().err

    # Corrupted settings JSON returns HTTP 400 on /api/health instead of 500
    bad_settings = tmp_path / "bad_settings.json"
    bad_settings.write_text("{not valid json", encoding="utf-8")
    app = create_app(settings_store=SettingsStore(storage_path=bad_settings, env_dir=tmp_path))
    with TestClient(app) as client:
        resp = client.get("/api/health")
        assert resp.status_code == 400


def test_local_origin_guard_blocks_cross_origin_http_and_ws(tmp_path: Path) -> None:
    import pytest
    from starlette.websockets import WebSocketDisconnect

    app = _build_test_app(tmp_path)
    with TestClient(app) as client:
        # Cross-origin state-changing HTTP request must be blocked with 403
        blocked = client.post(
            "/api/meeting/reset",
            headers={"Origin": "https://evil.example"},
        )
        assert blocked.status_code == 403

        # Localhost origin must be allowed
        allowed = client.post(
            "/api/meeting/reset",
            headers={"Origin": "http://127.0.0.1:8765"},
        )
        assert allowed.status_code == 200

        # Cross-origin WebSocket must be rejected with policy violation 1008
        with pytest.raises(WebSocketDisconnect) as exc_info:
            with client.websocket_connect(
                "/ws/meeting",
                headers={"Origin": "https://evil.example"},
            ):
                pass
        assert exc_info.value.code == 1008


def test_upload_size_limit_returns_413(tmp_path: Path) -> None:
    store = SettingsStore(storage_path=tmp_path / "settings.json", env_dir=tmp_path)
    app = create_app(
        settings_store=store,
        stt_factory=lambda cfg: _FakeSTT(),
        max_upload_bytes=128,
    )
    with TestClient(app) as client:
        resp = client.post(
            "/api/transcribe",
            files={"file": ("big.wav", b"0" * 512, "audio/wav")},
            data={"mode": "local"},
        )
        assert resp.status_code == 413


def test_settings_presets_ttl_cache_and_force_refresh(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    from audio2text.web import server as web_server

    calls = {"count": 0}
    real_get_presets = web_server.get_model_presets

    def _counting_presets(*args: Any, **kwargs: Any) -> dict[str, Any]:
        calls["count"] += 1
        return real_get_presets(*args, **kwargs)

    monkeypatch.setattr(web_server, "get_model_presets", _counting_presets)
    store = SettingsStore(storage_path=tmp_path / "settings.json", env_dir=tmp_path)
    app = create_app(settings_store=store, presets_cache_ttl_seconds=60.0)

    with TestClient(app) as client:
        r1 = client.get("/api/settings?probe_ollama=false&probe_openai=false")
        r2 = client.get("/api/settings?probe_ollama=false&probe_openai=false")
        assert r1.status_code == 200 and r2.status_code == 200
        assert calls["count"] == 1

        r3 = client.get("/api/settings?probe_ollama=false&probe_openai=false&force_refresh=true")
        assert r3.status_code == 200
        assert calls["count"] == 2


def test_session_cleanup_on_streamer_stop_failure_and_concurrent_start(tmp_path: Path) -> None:
    import pytest

    from audio2text.exceptions import Audio2TextError, AudioCaptureError
    from audio2text.web.session import MeetingSessionManager

    class _FailingStopStreamer:
        def stop(self) -> TranscriptResult:
            raise AudioCaptureError("simulated capture stop failure")

    store = SettingsStore(storage_path=tmp_path / "settings.json", env_dir=tmp_path)
    mgr = MeetingSessionManager(
        env_dir=tmp_path,
        settings_store=store,
        stt_factory=lambda cfg: _FakeSTT(),
        translator_factory=lambda **kwargs: _FakeTranslator(),
        summarizer_factory=lambda **kwargs: _FakeSummarizer(),
    )

    # Simulate an active session whose streamer.stop() raises
    mgr._streamer = _FailingStopStreamer()  # type: ignore[assignment]
    with pytest.raises(AudioCaptureError):
        mgr.stop_meeting(generate_memo=False)
    assert mgr.is_active is False
    assert mgr._streamer is None
    assert mgr._translation_executor is None

    # Simulate concurrent start_meeting() while _starting is True
    mgr._starting = True
    try:
        with pytest.raises(Audio2TextError, match="already active"):
            mgr.start_meeting(source="mic")
    finally:
        mgr._starting = False


def test_web_cli_handles_uvicorn_system_exit(monkeypatch: Any, capsys: Any) -> None:
    import uvicorn

    from audio2text.web import cli as web_cli

    def _fake_run(*args: Any, **kwargs: Any) -> None:
        raise SystemExit(1)

    monkeypatch.setattr(uvicorn, "run", _fake_run)
    code = web_cli.main(["--port", "8765"])
    assert code == 1
    assert "[Error]" in capsys.readouterr().err


def test_session_forced_split_triggers_sliding_context_and_refine(tmp_path: Path) -> None:
    from audio2text.realtime.models import RealtimeTranscriptEvent
    from audio2text.web.session import MeetingSessionManager

    seen_calls: list[tuple[str, Any]] = []

    class _ContextTrackingTranslator(TranslationProvider):
        @property
        def name(self) -> str:
            return "mock:ctx-tr"

        @property
        def model_name(self) -> str:
            return "mock"

        def is_available(self) -> bool:
            return True

        def translate_text(
            self,
            text: str,
            *,
            target_language: str = "en",
            source_language: str = "auto",
            context: list[tuple[str, str]] | None = None,
        ) -> TranslationResult:
            seen_calls.append((text, context))
            return TranslationResult(
                source_text=text,
                translated_text=f"[EN] {text}",
                source_language=source_language,
                target_language=target_language,
                provider=self.name,
                model=self.model_name,
            )

    store = SettingsStore(storage_path=tmp_path / "settings.json", env_dir=tmp_path)
    mgr = MeetingSessionManager(env_dir=tmp_path, settings_store=store)
    mgr._translator = _ContextTrackingTranslator()
    mgr._enable_translation = True
    mgr._target_language = "en"

    broadcasts: list[dict[str, Any]] = []
    mgr._broadcast = broadcasts.append  # type: ignore[method-assign]

    # Fragment 1: forced_split=True
    ev1 = RealtimeTranscriptEvent(
        segment=TranscriptSegment(start=0.0, end=6.0, text="어제 회의에서 논의한 내용을", language="ko", speaker="me"),
        channel="me",
        provider="mock",
        forced_split=True,
    )
    # Fragment 2: forced_split=False -> completes the sentence and triggers Pass 2 refine!
    ev2 = RealtimeTranscriptEvent(
        segment=TranscriptSegment(start=6.0, end=8.5, text="오늘 바로 반영하기로 했습니다.", language="ko", speaker="me"),
        channel="me",
        provider="mock",
        forced_split=False,
    )
    mgr._handle_segment(ev1)
    mgr._handle_segment(ev2)

    # Second call received fragment 1 as sliding context
    assert len(seen_calls) == 3  # frag1, frag2 (with ctx), merged refinement
    assert seen_calls[1][1] is not None and len(seen_calls[1][1]) == 1

    # Refine broadcast merged entry 2 into anchor entry 1
    refine_msgs = [m for m in broadcasts if m.get("type") == "refine"]
    assert len(refine_msgs) == 1
    assert refine_msgs[0]["data"]["anchor_id"] == 1
    assert refine_msgs[0]["data"]["merged_ids"] == [2]
    assert "어제 회의에서 논의한 내용을 오늘 바로 반영하기로 했습니다." in refine_msgs[0]["data"]["segment"]["text"]
    assert len(mgr._entries) == 1
    assert mgr._entries[0]["refined"] is True


def test_slow_speaker_incomplete_utterance_auto_merges_without_forced_split(tmp_path: Path) -> None:
    from audio2text.realtime.models import RealtimeTranscriptEvent
    from audio2text.web.session import MeetingSessionManager, is_incomplete_utterance

    # Multilingual incomplete-clause detection
    assert is_incomplete_utterance("오늘 회의에서 결정한 내용은") is True
    assert is_incomplete_utterance("그래서 다음 주까지 진행하려고 하는데") is True
    assert is_incomplete_utterance("We planned to launch because") is True
    assert is_incomplete_utterance("明日の会議ですが") is True
    assert is_incomplete_utterance("오늘 회의는 여기서 마치겠습니다.") is False
    assert is_incomplete_utterance("We will ship on Friday.") is False

    store = SettingsStore(storage_path=tmp_path / "settings.json", env_dir=tmp_path)
    mgr = MeetingSessionManager(env_dir=tmp_path, settings_store=store)
    mgr._translator = _FakeTranslator()
    mgr._enable_translation = True
    mgr._target_language = "en"

    broadcasts: list[dict[str, Any]] = []
    mgr._broadcast = broadcasts.append  # type: ignore[method-assign]

    # Slow speaker pauses mid-sentence -> forced_split=False, but ends with Korean particle "은"
    mgr._handle_segment(
        RealtimeTranscriptEvent(
            segment=TranscriptSegment(start=0.0, end=2.0, text="오늘 회의에서 결정한 내용은", language="ko", speaker="me"),
            channel="me",
            provider="cloud:openai-realtime",
            forced_split=False,
        )
    )
    mgr._handle_segment(
        RealtimeTranscriptEvent(
            segment=TranscriptSegment(start=2.8, end=5.0, text="금요일에 출시하는 것입니다.", language="ko", speaker="me"),
            channel="me",
            provider="cloud:openai-realtime",
            forced_split=False,
        )
    )

    refine_msgs = [m for m in broadcasts if m.get("type") == "refine"]
    assert len(refine_msgs) == 1
    assert refine_msgs[0]["data"]["anchor_id"] == 1
    assert refine_msgs[0]["data"]["merged_ids"] == [2]
    assert "오늘 회의에서 결정한 내용은 금요일에 출시하는 것입니다." in refine_msgs[0]["data"]["segment"]["text"]
    assert len(mgr._entries) == 1
    assert mgr._entries[0]["refined"] is True


def test_desktop_bridge_save_text_file_and_sanitize(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from audio2text.desktop.launcher import DesktopBridgeAPI, sanitize_filename

    assert sanitize_filename("Q4: Budget / Plan?.md") == "Q4_ Budget _ Plan_.md"
    assert sanitize_filename("   ") == "meeting_notes.md"

    fake_wv = SimpleNamespace(SAVE_DIALOG=20)
    target_file = tmp_path / "notes.md"

    class _FakeWindow:
        def __init__(self, result: Any) -> None:
            self.result = result
            self.calls: list[dict[str, Any]] = []

        def create_file_dialog(self, mode: Any, **kwargs: Any) -> Any:
            self.calls.append({"mode": mode, **kwargs})
            return self.result

    bridge = DesktopBridgeAPI(webview_module=fake_wv)
    # Without attached window
    uninit = bridge.save_text_file("notes.md", "# Title")
    assert uninit["saved"] is False
    assert "error" in uninit

    # Happy path
    win_ok = _FakeWindow(str(target_file))
    bridge.attach_window(win_ok)
    res_ok = bridge.save_text_file("Live: Meeting.md", "# Hello\n")
    assert res_ok == {"saved": True, "path": str(target_file)}
    assert target_file.read_text(encoding="utf-8") == "# Hello\n"
    assert win_ok.calls[0]["save_filename"] == "Live_ Meeting.md"

    # Cancelled dialog
    win_cancel = _FakeWindow(None)
    bridge.attach_window(win_cancel)
    res_cancel = bridge.save_text_file("notes.md", "# Hello")
    assert res_cancel == {"saved": False, "cancelled": True}


def test_api_key_env_local_management_and_masking(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    import httpx

    from audio2text.config import mask_api_key

    # Ensure OS env does not shadow tmp_path/.env.local during this test
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert mask_api_key(None) is None
    assert mask_api_key("short") == "••••"
    assert mask_api_key("sk-test-1234567890abcd") == "sk-t••••abcd"

    env_local = tmp_path / ".env.local"
    env_local.write_text("# User comment\nAUDIO2TEXT_LANGUAGE=ko\n", encoding="utf-8")
    settings_path = tmp_path / "settings.json"

    app = create_app(
        env_dir=str(tmp_path),
        settings_store=SettingsStore(storage_path=settings_path, env_dir=tmp_path),
        history_store=HistoryStore(storage_dir=tmp_path / "history"),
    )

    with TestClient(app) as client:
        # Initially unconfigured
        health = client.get("/api/health").json()
        assert health["openai_configured"] is False
        assert health["openai_key_masked"] is None

        # Save key via PUT /api/settings/api-key -> writes .env.local only, preserves other lines
        fake_key = "sk-proj-examplekey9876"
        put_res = client.put("/api/settings/api-key", json={"api_key": fake_key})
        assert put_res.status_code == 200
        put_body = put_res.json()
        assert put_body["openai_configured"] is True
        assert put_body["openai_key_masked"] == "sk-p••••9876"
        assert fake_key not in str(put_body)

        env_text = env_local.read_text(encoding="utf-8")
        assert "# User comment" in env_text
        assert "AUDIO2TEXT_LANGUAGE=ko" in env_text
        assert f"OPENAI_API_KEY={fake_key}" in env_text
        if settings_path.is_file():
            assert fake_key not in settings_path.read_text(encoding="utf-8")

        # GET /api/settings returns masked hint only, never raw key
        set_body = client.get("/api/settings?probe_openai=false").json()
        assert set_body["openai_configured"] is True
        assert set_body["openai_key_masked"] == "sk-p••••9876"
        assert fake_key not in str(set_body)

        # POST /api/settings/api-key/test (mocked httpx.get)
        class _FakeResp:
            status_code = 200

            def json(self) -> dict[str, Any]:
                return {"data": [{"id": "gpt-transcribe"}, {"id": "gpt-6-luna"}]}

        monkeypatch.setattr(httpx, "get", lambda *a, **kw: _FakeResp())
        test_res = client.post("/api/settings/api-key/test", json={})
        assert test_res.status_code == 200
        assert test_res.json() == {"ok": True, "model_count": 2}

        # Reject multiline injection
        bad_res = client.put("/api/settings/api-key", json={"api_key": "sk-abc\nEVIL=1"})
        assert bad_res.status_code == 400

        # DELETE /api/settings/api-key removes key from .env.local
        del_res = client.delete("/api/settings/api-key")
        assert del_res.status_code == 200
        assert del_res.json()["removed"] is True
        assert del_res.json()["openai_configured"] is False
        assert "OPENAI_API_KEY" not in env_local.read_text(encoding="utf-8")
        assert "AUDIO2TEXT_LANGUAGE=ko" in env_local.read_text(encoding="utf-8")
