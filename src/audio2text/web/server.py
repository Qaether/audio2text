"""Local Web UI and REST/WebSocket API server powered by FastAPI."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import sys
import tempfile
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from audio2text.config import (
    DEFAULT_SOURCE_LANGUAGE_PRESETS,
    DEFAULT_TARGET_LANGUAGE,
    DEFAULT_TARGET_LANGUAGE_PRESETS,
    TranscribeConfig,
    mask_api_key,
    remove_env_local_secret,
    save_env_local_secret,
    validate_language_code,
)
from audio2text.diarization import DiarizerProvider, create_diarizer
from audio2text.exceptions import Audio2TextError, HistoryError
from audio2text.formatters.export import format_transcript
from audio2text.history import HistoryStore, MeetingRecord
from audio2text.models import TranscriptResult
from audio2text.pipeline import Transcriber
from audio2text.providers import create_stt_provider
from audio2text.providers.base import STTProvider
from audio2text.realtime.base import AudioCaptureBackend
from audio2text.realtime.factory import CaptureSource, create_capture_backend, list_capture_devices
from audio2text.settings_store import SettingsStore, get_model_presets
from audio2text.summarizer import SummarizerProvider, create_summarizer, list_note_templates
from audio2text.translator import TranslationProvider, create_translator
from audio2text.web.session import MeetingSessionManager

def _resolve_static_dir() -> Path:
    """Resolve web static assets in both source and PyInstaller frozen bundles."""
    meipass = getattr(sys, "_MEIPASS", None)
    if getattr(sys, "frozen", False) and meipass:
        bundled = Path(meipass) / "audio2text" / "web" / "static"
        if bundled.is_dir():
            return bundled
    return Path(__file__).parent / "static"


_STATIC_DIR = _resolve_static_dir()
logger = logging.getLogger(__name__)
_ALLOWED_LOCAL_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1", "testserver"})
DEFAULT_MAX_UPLOAD_BYTES = 500 * 1024 * 1024  # 500 MB
_UPLOAD_READ_CHUNK_BYTES = 1024 * 1024  # 1 MB
_MODEL_PRESETS_CACHE_TTL_SECONDS = 300.0


def _is_allowed_local_origin(origin: str | None) -> bool:
    """Allow requests with no Origin header (non-browser/local) or loopback origins only."""
    if not origin:
        return True
    try:
        parsed = urlparse(origin)
        host = (parsed.hostname or "").lower()
        return parsed.scheme in {"http", "https"} and host in _ALLOWED_LOCAL_HOSTS
    except ValueError:
        return False


class TranslateRequest(BaseModel):
    text: str = Field(..., min_length=1)
    source_language: str = "auto"
    target_language: str = DEFAULT_TARGET_LANGUAGE


class SummarizeRequest(BaseModel):
    transcript: dict[str, Any]
    target_language: str = DEFAULT_TARGET_LANGUAGE
    title: str | None = None
    note_template: str = "standard"


class MeetingStartRequest(BaseModel):
    source: CaptureSource = "mic"
    language: str | None = None
    target_language: str | None = None
    enable_translation: bool = True
    speaker_count: int = Field(default=1, ge=1, le=20)
    vad_eagerness: str | None = None
    title: str = "Live Meeting"
    note_template: str = "standard"
    mic_device: int | str | None = None
    loopback_device: int | str | None = None


class MeetingStopRequest(BaseModel):
    generate_memo: bool = True
    note_template: str | None = None


class SpeakerRenameRequest(BaseModel):
    mapping: dict[str, str] = Field(..., min_length=1)


class TitleRenameRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)


class SettingsUpdateRequest(BaseModel):
    source_language: str | None = None
    target_language: str | None = None
    openai_stt_model: str | None = None
    openai_translate_model: str | None = None
    openai_summary_model: str | None = None
    vad_silence_seconds: float | None = None
    vad_max_utterance_seconds: float | None = None


class ApiKeyUpdateRequest(BaseModel):
    api_key: str = Field(..., min_length=1, max_length=512)


class ApiKeyTestRequest(BaseModel):
    api_key: str | None = Field(default=None, max_length=512)


def create_app(
    *,
    env_dir: str | None = None,
    settings_store: SettingsStore | None = None,
    history_store: HistoryStore | None = None,
    stt_factory: Callable[[TranscribeConfig], STTProvider] | None = None,
    translator_factory: Callable[..., TranslationProvider] | None = None,
    summarizer_factory: Callable[..., SummarizerProvider] | None = None,
    diarizer_factory: Callable[..., DiarizerProvider] | None = None,
    capture_factory: Callable[..., AudioCaptureBackend] | None = None,
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
    presets_cache_ttl_seconds: float = _MODEL_PRESETS_CACHE_TTL_SECONDS,
) -> FastAPI:
    """Create a FastAPI local web application with dependency injection support."""
    resolved_settings_store = settings_store or SettingsStore(env_dir=env_dir)
    resolved_history_store = history_store or HistoryStore()
    presets_cache: dict[tuple[str, bool], tuple[float, dict[str, Any]]] = {}

    def _get_cached_presets(
        *,
        openai_api_key: str | None,
        probe_openai: bool,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        key_hash = hashlib.sha256((openai_api_key or "").encode("utf-8")).hexdigest()[:16]
        cache_key = (key_hash, probe_openai)
        now = time.monotonic()
        if not force_refresh and presets_cache_ttl_seconds > 0:
            cached = presets_cache.get(cache_key)
            if cached is not None and (now - cached[0]) < presets_cache_ttl_seconds:
                return cached[1]
        presets = get_model_presets(
            openai_api_key=openai_api_key,
            probe_openai=probe_openai,
        )
        presets_cache[cache_key] = (now, presets)
        return presets

    resolved_stt_factory = stt_factory or create_stt_provider
    resolved_translator_factory = translator_factory or create_translator
    resolved_summarizer_factory = summarizer_factory or create_summarizer
    resolved_diarizer_factory = diarizer_factory or create_diarizer
    resolved_capture_factory = capture_factory or create_capture_backend

    session_manager = MeetingSessionManager(
        env_dir=env_dir,
        settings_store=resolved_settings_store,
        stt_factory=stt_factory,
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
            except Exception as exc:
                logger.warning("Failed to stop active meeting during server shutdown: %s", exc)

    app = FastAPI(
        title="audio2text Local Meeting Assistant",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.session_manager = session_manager
    app.state.settings_store = resolved_settings_store
    app.state.history_store = resolved_history_store

    @app.middleware("http")
    async def local_origin_guard(request: Request, call_next: Callable[..., Any]) -> Any:
        # Block cross-site state-changing requests (CSRF) from external web pages
        if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
            origin = request.headers.get("origin")
            if not _is_allowed_local_origin(origin):
                logger.warning("Blocked cross-origin %s %s from origin=%s", request.method, request.url.path, origin)
                return JSONResponse(
                    status_code=403,
                    content={"detail": "Cross-origin requests are not allowed on the local server."},
                )
        return await call_next(request)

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
        try:
            settings = resolved_settings_store.load()
            cfg = TranscribeConfig.from_env(env_dir=env_dir)
        except Audio2TextError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "status": "ok",
            "platform": sys.platform,
            "source_language_presets": list(DEFAULT_SOURCE_LANGUAGE_PRESETS),
            "target_language_presets": list(DEFAULT_TARGET_LANGUAGE_PRESETS),
            "target_language_default": settings.target_language,
            "note_templates": list_note_templates(),
            "openai_configured": bool(cfg.openai_api_key),
            "openai_key_masked": mask_api_key(cfg.openai_api_key),
            "meeting_active": session_manager.is_active,
            "active_models": {
                "openai_stt": settings.openai_stt_model,
                "openai_translate": settings.openai_translate_model,
                "openai_summary": settings.openai_summary_model,
            },
        }

    @app.get("/api/settings")
    async def get_settings(
        probe_openai: bool = True,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        try:
            settings = resolved_settings_store.load()
            cfg = TranscribeConfig.from_env(env_dir=env_dir)
            presets = await asyncio.to_thread(
                _get_cached_presets,
                openai_api_key=cfg.openai_api_key,
                probe_openai=probe_openai,
                force_refresh=force_refresh,
            )
            return {
                "settings": settings.to_dict(),
                "presets": presets,
                "openai_configured": bool(cfg.openai_api_key),
                "openai_key_masked": mask_api_key(cfg.openai_api_key),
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
                openai_api_key=cfg.openai_api_key,
                probe_openai=False,
            )
            return {
                "settings": reset.to_dict(),
                "presets": presets,
                "openai_configured": bool(cfg.openai_api_key),
                "openai_key_masked": mask_api_key(cfg.openai_api_key),
            }
        except Audio2TextError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.put("/api/settings/api-key")
    async def save_api_key(req: ApiKeyUpdateRequest) -> dict[str, Any]:
        try:
            save_env_local_secret("OPENAI_API_KEY", req.api_key, env_dir=env_dir)
            presets_cache.clear()
            cfg = TranscribeConfig.from_env(env_dir=env_dir)
            return {
                "openai_configured": bool(cfg.openai_api_key),
                "openai_key_masked": mask_api_key(cfg.openai_api_key),
                "saved": True,
            }
        except Audio2TextError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/settings/api-key")
    async def delete_api_key() -> dict[str, Any]:
        try:
            removed = remove_env_local_secret("OPENAI_API_KEY", env_dir=env_dir)
            presets_cache.clear()
            cfg = TranscribeConfig.from_env(env_dir=env_dir)
            return {
                "removed": removed,
                "openai_configured": bool(cfg.openai_api_key),
                "openai_key_masked": mask_api_key(cfg.openai_api_key),
            }
        except Audio2TextError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/settings/api-key/test")
    async def test_api_key(req: ApiKeyTestRequest | None = None) -> dict[str, Any]:
        candidate = (req.api_key or "").strip() if req is not None else ""
        if not candidate:
            cfg = TranscribeConfig.from_env(env_dir=env_dir)
            candidate = (cfg.openai_api_key or "").strip()
        if not candidate:
            raise HTTPException(status_code=400, detail="No OpenAI API key provided or configured.")

        def _probe() -> dict[str, Any]:
            import httpx

            try:
                resp = httpx.get(
                    "https://api.openai.com/v1/models",
                    headers={"Authorization": f"Bearer {candidate}"},
                    timeout=8.0,
                )
            except httpx.HTTPError as exc:
                return {"ok": False, "detail": f"Network error reaching OpenAI API: {exc}"}
            if resp.status_code == 200:
                data = resp.json()
                count = len(data.get("data", [])) if isinstance(data, dict) else 0
                return {"ok": True, "model_count": count}
            if resp.status_code == 401:
                return {"ok": False, "detail": "Authentication failed (HTTP 401). Please check your API key."}
            return {"ok": False, "detail": f"OpenAI API returned HTTP {resp.status_code}."}

        return await asyncio.to_thread(_probe)

    @app.get("/api/devices")
    async def get_devices() -> dict[str, Any]:
        devices = list_capture_devices()
        return {"devices": [dev.to_dict() for dev in devices]}

    @app.post("/api/transcribe")
    async def transcribe_upload(
        file: UploadFile = File(...),
        language: str | None = Form(None),
        target_language: str | None = Form(None),
        translate: bool = Form(False),
        summarize: bool = Form(False),
        note_template: str = Form("standard"),
        diarize: bool = Form(False),
        num_speakers: int | None = Form(None),
        title: str | None = Form(None),
    ) -> dict[str, Any]:
        if not file.filename:
            raise HTTPException(status_code=400, detail="Please select an audio file to upload.")

        suffix = Path(file.filename).suffix or ".wav"
        notices: list[str] = []

        try:
            settings = resolved_settings_store.load()
            norm_lang = validate_language_code(language or settings.source_language, allow_auto=True)
            norm_target = validate_language_code(
                target_language or settings.target_language,
                allow_auto=False,
            )
            config = settings.to_transcribe_config(
                env_dir=env_dir,
                language=norm_lang,
                target_language=norm_target,
            )
            on_fallback = lambda reason, _: notices.append(reason)
            provider = resolved_stt_factory(config)
            transcriber = Transcriber(config, provider=provider)

            with tempfile.TemporaryDirectory(prefix="audio2text_upload_") as tmp_dir:
                temp_path = Path(tmp_dir) / f"upload{suffix}"
                total_bytes = 0
                try:
                    with temp_path.open("wb") as out_fp:
                        while True:
                            chunk = await file.read(_UPLOAD_READ_CHUNK_BYTES)
                            if not chunk:
                                break
                            total_bytes += len(chunk)
                            if total_bytes > max_upload_bytes:
                                limit_mb = max_upload_bytes / (1024 * 1024)
                                raise HTTPException(
                                    status_code=413,
                                    detail=f"Uploaded file exceeds maximum allowed size ({limit_mb:.0f} MB).",
                                )
                            out_fp.write(chunk)
                finally:
                    await file.close()

                if total_bytes == 0:
                    raise HTTPException(status_code=400, detail="Uploaded file is empty.")

                def _run_pipeline() -> dict[str, Any]:
                    transcript = transcriber.transcribe(temp_path)
                    transcript.source_path = file.filename

                    diarization_dict: dict[str, Any] | None = None
                    if diarize and transcript.segments:
                        diarizer = resolved_diarizer_factory(
                            mode="auto",
                            env_dir=env_dir,
                            on_fallback=on_fallback,
                        )
                        transcript, dia_result = diarizer.diarize_transcript(
                            temp_path,
                            transcript,
                            num_speakers=num_speakers,
                        )
                        diarization_dict = dia_result.to_dict()

                    translations_list: list[dict[str, Any]] = []
                    translated_objs = None
                    if translate and transcript.segments:
                        translator = resolved_translator_factory(
                            env_dir=env_dir,
                            openai_model=settings.openai_translate_model,
                        )
                        translated_objs = translator.translate_transcript(
                            transcript,
                            target_language=norm_target,
                        )
                        translations_list = [item.to_dict() for item in translated_objs]

                    memo_dict: dict[str, Any] | None = None
                    if summarize and (transcript.segments or transcript.text):
                        summarizer = resolved_summarizer_factory(
                            env_dir=env_dir,
                            openai_model=settings.openai_summary_model,
                        )
                        memo = summarizer.summarize(
                            transcript,
                            target_language=norm_target,
                            title=title or Path(file.filename or "Meeting Notes").stem,
                            translated_segments=translated_objs,
                            template=note_template,
                        )
                        memo_dict = memo.to_dict()

                    exports_dict = {
                        "txt": format_transcript(transcript, "txt"),
                        "srt": format_transcript(transcript, "srt"),
                        "vtt": format_transcript(transcript, "vtt"),
                        "json": format_transcript(transcript, "json"),
                        "markdown": memo_dict["markdown"] if memo_dict else None,
                    }

                    history_id: str | None = None
                    if transcript.segments or transcript.text:
                        try:
                            rec = MeetingRecord(
                                title=title or Path(file.filename or "Audio Transcription").stem,
                                source_type="file",
                                source_name=file.filename,
                                language=transcript.language,
                                target_language=norm_target,
                                transcript=transcript.to_dict(),
                                translations=translations_list,
                                memo=memo_dict,
                                exports=exports_dict,
                            )
                            resolved_history_store.save(rec)
                            history_id = rec.id
                        except HistoryError as exc:
                            logger.warning("Failed to auto-save file transcription to history: %s", exc)

                    return {
                        "history_id": history_id,
                        "transcript": transcript.to_dict(),
                        "diarization": diarization_dict,
                        "translations": translations_list,
                        "memo": memo_dict,
                        "exports": exports_dict,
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
                env_dir=env_dir,
                openai_model=settings.openai_translate_model,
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
                env_dir=env_dir,
                openai_model=settings.openai_summary_model,
            )
            memo = await asyncio.to_thread(
                summarizer.summarize,
                transcript,
                target_language=req.target_language,
                title=req.title,
                template=req.note_template,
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
                enable_translation=req.enable_translation,
                speaker_count=req.speaker_count,
                vad_eagerness=req.vad_eagerness,
                title=req.title,
                note_template=req.note_template,
                mic_device=req.mic_device,
                loopback_device=req.loopback_device,
            )
        except Audio2TextError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/meeting/stop")
    async def meeting_stop(req: MeetingStopRequest | None = None) -> dict[str, Any]:
        generate_memo = req.generate_memo if req is not None else True
        note_template = req.note_template if req is not None else None
        try:
            state = await asyncio.to_thread(
                session_manager.stop_meeting,
                generate_memo=generate_memo,
                note_template=note_template,
            )
            transcript_dict = state.get("transcript")
            if isinstance(transcript_dict, dict) and (
                transcript_dict.get("segments") or transcript_dict.get("text")
            ):
                try:
                    memo_dict = state.get("memo")
                    raw_title = str(state.get("title") or "").strip()
                    ai_title = (
                        str(memo_dict.get("title") or "").strip()
                        if isinstance(memo_dict, dict)
                        else ""
                    )
                    resolved_title = (
                        ai_title
                        if ai_title and raw_title.lower() in {"", "live meeting"}
                        else (raw_title or ai_title or "Live Meeting")
                    )
                    exports_dict: dict[str, Any] = {}
                    try:
                        tr_obj = TranscriptResult.from_dict(transcript_dict)
                        exports_dict = {
                            "txt": format_transcript(tr_obj, "txt"),
                            "srt": format_transcript(tr_obj, "srt"),
                            "vtt": format_transcript(tr_obj, "vtt"),
                            "json": format_transcript(tr_obj, "json"),
                            "markdown": (
                                memo_dict.get("markdown")
                                if isinstance(memo_dict, dict)
                                else None
                            ),
                        }
                    except (Audio2TextError, ValueError, KeyError) as exc:
                        logger.debug("Skipped live export pre-generation: %s", exc)

                    rec = MeetingRecord(
                        title=resolved_title,
                        source_type="live",
                        source_name=str(state.get("source") or "live"),
                        language=str(transcript_dict.get("language") or "auto"),
                        target_language=str(state.get("target_language") or DEFAULT_TARGET_LANGUAGE),
                        transcript=transcript_dict,
                        translations=list(state.get("entries") or []),
                        memo=memo_dict,
                        exports=exports_dict,
                    )
                    resolved_history_store.save(rec)
                    state["history_id"] = rec.id
                    state["title"] = resolved_title
                except (HistoryError, RuntimeError) as exc:
                    logger.warning("Failed to auto-save live meeting to history: %s", exc)
            return state
        except Audio2TextError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/history")
    async def list_history(q: str | None = None, limit: int = 100) -> dict[str, Any]:
        try:
            items = await asyncio.to_thread(
                resolved_history_store.list_summaries,
                query=q,
                limit=limit,
            )
            return {"items": [item.to_dict() for item in items]}
        except HistoryError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/history/{record_id}")
    async def get_history_record(record_id: str) -> dict[str, Any]:
        try:
            record = await asyncio.to_thread(resolved_history_store.get, record_id)
            return record.to_dict()
        except HistoryError as exc:
            status = 404 if "not found" in str(exc).lower() else 400
            raise HTTPException(status_code=status, detail=str(exc)) from exc

    @app.patch("/api/history/{record_id}/speakers")
    async def rename_history_speakers(record_id: str, req: SpeakerRenameRequest) -> dict[str, Any]:
        try:
            updated = await asyncio.to_thread(
                resolved_history_store.rename_speakers,
                record_id,
                req.mapping,
            )
            return updated.to_dict()
        except HistoryError as exc:
            status = 404 if "not found" in str(exc).lower() else 400
            raise HTTPException(status_code=status, detail=str(exc)) from exc

    @app.patch("/api/history/{record_id}/title")
    async def rename_history_title(record_id: str, req: TitleRenameRequest) -> dict[str, Any]:
        try:
            updated = await asyncio.to_thread(
                resolved_history_store.rename_title,
                record_id,
                req.title,
            )
            return updated.to_dict()
        except HistoryError as exc:
            status = 404 if "not found" in str(exc).lower() else 400
            raise HTTPException(status_code=status, detail=str(exc)) from exc

    @app.delete("/api/history")
    async def clear_all_history() -> dict[str, Any]:
        try:
            deleted = await asyncio.to_thread(resolved_history_store.clear_all)
            return {"deleted_count": deleted}
        except HistoryError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/history/{record_id}")
    async def delete_history_record(record_id: str) -> dict[str, Any]:
        try:
            await asyncio.to_thread(resolved_history_store.delete, record_id)
            return {"deleted": record_id}
        except HistoryError as exc:
            status = 404 if "not found" in str(exc).lower() else 400
            raise HTTPException(status_code=status, detail=str(exc)) from exc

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
        origin = websocket.headers.get("origin")
        if not _is_allowed_local_origin(origin):
            logger.warning("Rejected cross-origin WebSocket connection from origin=%s", origin)
            await websocket.close(code=1008)
            return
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
            logger.debug("Meeting WebSocket client disconnected")
        finally:
            session_manager.unsubscribe(queue)

    return app
