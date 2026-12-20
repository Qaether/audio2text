"""Local Web UI and REST/WebSocket API server powered by FastAPI."""

from __future__ import annotations

import asyncio
import sys
import tempfile
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from audio2text.config import (
    DEFAULT_SOURCE_LANGUAGE_PRESETS,
    DEFAULT_TARGET_LANGUAGE,
    DEFAULT_TARGET_LANGUAGE_PRESETS,
    TranscribeConfig,
    validate_language_code,
)
from audio2text.exceptions import Audio2TextError
from audio2text.formatters.export import format_transcript
from audio2text.models import TranscriptResult
from audio2text.pipeline import Transcriber
from audio2text.providers.base import STTProvider
from audio2text.providers.hybrid import create_stt_provider
from audio2text.realtime.base import AudioCaptureBackend
from audio2text.realtime.factory import CaptureSource, create_capture_backend, list_capture_devices
from audio2text.settings_store import SettingsStore, get_model_presets
from audio2text.summarizer.base import SummarizerProvider
from audio2text.summarizer.hybrid import create_summarizer
from audio2text.translator.base import TranslationProvider
from audio2text.translator.hybrid import create_translator
from audio2text.web.session import MeetingSessionManager

_STATIC_DIR = Path(__file__).parent / "static"


class TranslateRequest(BaseModel):
    text: str = Field(..., min_length=1)
    source_language: str = "auto"
    target_language: str = DEFAULT_TARGET_LANGUAGE
    mode: str | None = None
    prefer: str | None = None


class SummarizeRequest(BaseModel):
    transcript: dict[str, Any]
    target_language: str = DEFAULT_TARGET_LANGUAGE
    title: str | None = None
    mode: str | None = None
    prefer: str | None = None


class MeetingStartRequest(BaseModel):
    source: CaptureSource = "mic"
    language: str | None = None
    target_language: str | None = None
    mode: str | None = None
    prefer: str | None = None
    local_model: str | None = None
    enable_translation: bool = True
    title: str = "Live Meeting"
    mic_device: int | str | None = None
    loopback_device: int | str | None = None


class MeetingStopRequest(BaseModel):
    generate_memo: bool = True


class SettingsUpdateRequest(BaseModel):
    mode: str | None = None
    prefer: str | None = None
    source_language: str | None = None
    target_language: str | None = None
    openai_stt_model: str | None = None
    openai_translate_model: str | None = None
    openai_summary_model: str | None = None
    local_stt_model: str | None = None
    local_device: str | None = None
    local_compute_type: str | None = None
    ollama_base_url: str | None = None
    ollama_model: str | None = None
    vad_silence_seconds: float | None = None
    vad_max_utterance_seconds: float | None = None


def create_app(
    *,
    env_dir: str | None = None,
    settings_store: SettingsStore | None = None,
    stt_factory: Callable[[TranscribeConfig, Callable[[str, Exception | None], None] | None], STTProvider]
    | None = None,
    translator_factory: Callable[..., TranslationProvider] | None = None,
    summarizer_factory: Callable[..., SummarizerProvider] | None = None,
    capture_factory: Callable[..., AudioCaptureBackend] | None = None,
) -> FastAPI:
    """Create a FastAPI local web application with dependency injection support."""
    resolved_settings_store = settings_store or SettingsStore(env_dir=env_dir)
    resolved_stt_factory = stt_factory or (
        lambda cfg, cb: create_stt_provider(cfg, on_fallback=cb)
    )
    resolved_translator_factory = translator_factory or create_translator
    resolved_summarizer_factory = summarizer_factory or create_summarizer
    resolved_capture_factory = capture_factory or create_capture_backend

    session_manager = MeetingSessionManager(
        env_dir=env_dir,
        settings_store=resolved_settings_store,
        stt_factory=resolved_stt_factory,
        translator_factory=resolved_translator_factory,
        summarizer_factory=resolved_summarizer_factory,
        capture_factory=resolved_capture_factory,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        session_manager.attach_loop(asyncio.get_running_loop())
        yield
        if session_manager.is_active:
            try:
                session_manager.stop_meeting(generate_memo=False)
            except Exception:
                pass

    app = FastAPI(
        title="audio2text Local Meeting Assistant",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.session_manager = session_manager
    app.state.settings_store = resolved_settings_store

    if _STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        index_file = _STATIC_DIR / "index.html"
        if not index_file.is_file():
            raise HTTPException(status_code=404, detail="Web UI static assets not found.")
        return FileResponse(index_file)

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        settings = resolved_settings_store.load()
        cfg = TranscribeConfig.from_env(env_dir=env_dir)
        return {
            "status": "ok",
            "platform": sys.platform,
            "mode_default": settings.mode,
            "source_language_presets": list(DEFAULT_SOURCE_LANGUAGE_PRESETS),
            "target_language_presets": list(DEFAULT_TARGET_LANGUAGE_PRESETS),
            "target_language_default": settings.target_language,
            "openai_configured": bool(cfg.openai_api_key),
            "meeting_active": session_manager.is_active,
            "active_models": {
                "openai_stt": settings.openai_stt_model,
                "openai_translate": settings.openai_translate_model,
                "openai_summary": settings.openai_summary_model,
                "local_stt": settings.local_stt_model,
                "ollama": settings.ollama_model,
            },
        }

    @app.get("/api/settings")
    async def get_settings(
        probe_ollama: bool = True,
        probe_openai: bool = True,
    ) -> dict[str, Any]:
        try:
            settings = resolved_settings_store.load()
            cfg = TranscribeConfig.from_env(env_dir=env_dir)
            presets = await asyncio.to_thread(
                get_model_presets,
                settings.ollama_base_url if probe_ollama else None,
                openai_api_key=cfg.openai_api_key,
                probe_openai=probe_openai,
            )
            return {
                "settings": settings.to_dict(),
                "presets": presets,
                "openai_configured": bool(cfg.openai_api_key),
            }
        except Audio2TextError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.put("/api/settings")
    async def update_settings(req: SettingsUpdateRequest) -> dict[str, Any]:
        try:
            patch = req.model_dump(exclude_none=True)
            updated = resolved_settings_store.update(patch)
            cfg = TranscribeConfig.from_env(env_dir=env_dir)
            presets = await asyncio.to_thread(
                get_model_presets,
                updated.ollama_base_url,
                openai_api_key=cfg.openai_api_key,
                probe_openai=False,
            )
            return {
                "settings": updated.to_dict(),
                "presets": presets,
                "openai_configured": bool(cfg.openai_api_key),
            }
        except Audio2TextError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/settings/reset")
    async def reset_settings() -> dict[str, Any]:
        try:
            reset = resolved_settings_store.reset()
            cfg = TranscribeConfig.from_env(env_dir=env_dir)
            presets = await asyncio.to_thread(
                get_model_presets,
                reset.ollama_base_url,
                openai_api_key=cfg.openai_api_key,
                probe_openai=False,
            )
            return {
                "settings": reset.to_dict(),
                "presets": presets,
                "openai_configured": bool(cfg.openai_api_key),
            }
        except Audio2TextError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/devices")
    async def get_devices() -> dict[str, Any]:
        devices = list_capture_devices()
        return {"devices": [dev.to_dict() for dev in devices]}

    @app.post("/api/transcribe")
    async def transcribe_upload(
        file: UploadFile = File(...),
        mode: str | None = Form(None),
        prefer: str | None = Form(None),
        language: str | None = Form(None),
        target_language: str | None = Form(None),
        local_model: str | None = Form(None),
        translate: bool = Form(False),
        summarize: bool = Form(False),
        title: str | None = Form(None),
    ) -> dict[str, Any]:
        if not file.filename:
            raise HTTPException(status_code=400, detail="Please select an audio file to upload.")

        suffix = Path(file.filename).suffix or ".wav"
        notices: list[str] = []

        try:
            settings = resolved_settings_store.load()
            eff_mode = mode or settings.mode
            eff_prefer = prefer or settings.prefer
            norm_lang = validate_language_code(language or settings.source_language, allow_auto=True)
            norm_target = validate_language_code(
                target_language or settings.target_language,
                allow_auto=False,
            )
            config = settings.to_transcribe_config(
                env_dir=env_dir,
                mode=eff_mode,
                prefer=eff_prefer,
                language=norm_lang,
                target_language=norm_target,
                local_model=local_model or settings.local_stt_model,
            )
            on_fallback = lambda reason, _: notices.append(reason)
            provider = resolved_stt_factory(config, on_fallback)
            transcriber = Transcriber(config, provider=provider)

            raw_bytes = await file.read()
            if not raw_bytes:
                raise HTTPException(status_code=400, detail="Uploaded file is empty.")

            def _run_pipeline() -> dict[str, Any]:
                with tempfile.TemporaryDirectory(prefix="audio2text_upload_") as tmp_dir:
                    temp_path = Path(tmp_dir) / f"upload{suffix}"
                    temp_path.write_bytes(raw_bytes)
                    transcript = transcriber.transcribe(temp_path)
                    transcript.source_path = file.filename

                translations_list: list[dict[str, Any]] = []
                translated_objs = None
                if translate and transcript.segments:
                    translator = resolved_translator_factory(
                        mode=eff_mode,
                        prefer=eff_prefer,
                        env_dir=env_dir,
                        openai_model=settings.openai_translate_model,
                        ollama_base_url=settings.ollama_base_url,
                        ollama_model=settings.ollama_model,
                        on_fallback=on_fallback,
                    )
                    translated_objs = translator.translate_transcript(
                        transcript,
                        target_language=norm_target,
                    )
                    translations_list = [item.to_dict() for item in translated_objs]

                memo_dict: dict[str, Any] | None = None
                if summarize and (transcript.segments or transcript.text):
                    summarizer = resolved_summarizer_factory(
                        mode=eff_mode,
                        prefer=eff_prefer,
                        env_dir=env_dir,
                        openai_model=settings.openai_summary_model,
                        ollama_base_url=settings.ollama_base_url,
                        ollama_model=settings.ollama_model,
                        on_fallback=on_fallback,
                    )
                    memo = summarizer.summarize(
                        transcript,
                        target_language=norm_target,
                        title=title or Path(file.filename or "Meeting Notes").stem,
                        translated_segments=translated_objs,
                    )
                    memo_dict = memo.to_dict()

                return {
                    "transcript": transcript.to_dict(),
                    "translations": translations_list,
                    "memo": memo_dict,
                    "exports": {
                        "txt": format_transcript(transcript, "txt"),
                        "srt": format_transcript(transcript, "srt"),
                        "vtt": format_transcript(transcript, "vtt"),
                        "json": format_transcript(transcript, "json"),
                        "markdown": memo_dict["markdown"] if memo_dict else None,
                    },
                    "notices": notices,
                }

            return await asyncio.to_thread(_run_pipeline)
        except HTTPException:
            raise
        except Audio2TextError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Server error during transcription: {exc}") from exc

    @app.post("/api/translate")
    async def translate_text_api(req: TranslateRequest) -> dict[str, Any]:
        try:
            settings = resolved_settings_store.load()
            translator = resolved_translator_factory(
                mode=req.mode or settings.mode,
                prefer=req.prefer or settings.prefer,
                env_dir=env_dir,
                openai_model=settings.openai_translate_model,
                ollama_base_url=settings.ollama_base_url,
                ollama_model=settings.ollama_model,
            )
            result = await asyncio.to_thread(
                translator.translate_text,
                req.text,
                target_language=req.target_language,
                source_language=req.source_language,
            )
            return result.to_dict()
        except Audio2TextError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/summarize")
    async def summarize_api(req: SummarizeRequest) -> dict[str, Any]:
        try:
            settings = resolved_settings_store.load()
            transcript = TranscriptResult.from_dict(req.transcript)
            summarizer = resolved_summarizer_factory(
                mode=req.mode or settings.mode,
                prefer=req.prefer or settings.prefer,
                env_dir=env_dir,
                openai_model=settings.openai_summary_model,
                ollama_base_url=settings.ollama_base_url,
                ollama_model=settings.ollama_model,
            )
            memo = await asyncio.to_thread(
                summarizer.summarize,
                transcript,
                target_language=req.target_language,
                title=req.title,
            )
            return memo.to_dict()
        except (Audio2TextError, ValueError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/meeting/start")
    async def meeting_start(req: MeetingStartRequest) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(
                session_manager.start_meeting,
                source=req.source,
                language=req.language,
                target_language=req.target_language,
                mode=req.mode,
                prefer=req.prefer,
                local_model=req.local_model,
                enable_translation=req.enable_translation,
                title=req.title,
                mic_device=req.mic_device,
                loopback_device=req.loopback_device,
            )
        except Audio2TextError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/meeting/stop")
    async def meeting_stop(req: MeetingStopRequest | None = None) -> dict[str, Any]:
        generate_memo = req.generate_memo if req is not None else True
        try:
            return await asyncio.to_thread(
                session_manager.stop_meeting,
                generate_memo=generate_memo,
            )
        except Audio2TextError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/meeting/reset")
    async def meeting_reset() -> dict[str, Any]:
        try:
            return await asyncio.to_thread(session_manager.reset_session)
        except Audio2TextError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/meeting/state")
    async def meeting_state() -> dict[str, Any]:
        return session_manager.get_state()

    @app.websocket("/ws/meeting")
    async def meeting_websocket(websocket: WebSocket) -> None:
        await websocket.accept()
        queue = session_manager.subscribe()
        try:
            await websocket.send_json({"type": "snapshot", "data": session_manager.get_state()})
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=20.0)
                    await websocket.send_json(event)
                except asyncio.TimeoutError:
                    await websocket.send_json({"type": "ping"})
        except WebSocketDisconnect:
            pass
        finally:
            session_manager.unsubscribe(queue)

    return app
