"""Real-time meeting session manager, async translation pool, and WebSocket broadcaster.

Broadcasts transcribed segments immediately without waiting for translation, while
running translations concurrently on a dedicated thread pool to minimize latency.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from audio2text.config import DEFAULT_TARGET_LANGUAGE, TranscribeConfig, validate_language_code
from audio2text.exceptions import (
    Audio2TextError,
    AudioCaptureError,
    OfflineFallbackError,
    ProviderError,
    SummarizationError,
    TranslationError,
)
from audio2text.models import TranscriptResult, TranscriptSegment
from audio2text.providers.base import STTProvider
from audio2text.providers.hybrid import create_stt_provider
from audio2text.realtime.base import AudioCaptureBackend
from audio2text.realtime.factory import CaptureSource, create_capture_backend
from audio2text.realtime.models import RealtimeTranscriptEvent
from audio2text.realtime.stream import RealtimeTranscriber
from audio2text.settings_store import AppSettings, SettingsStore
from audio2text.summarizer.base import SummarizerProvider
from audio2text.summarizer.hybrid import create_summarizer
from audio2text.summarizer.models import MeetingMemo
from audio2text.translator.base import TranslationProvider
from audio2text.translator.hybrid import create_translator
from audio2text.translator.models import TranslatedSegment

logger = logging.getLogger(__name__)


class MeetingSessionManager:
    """Coordinates live audio capture, async translation, and meeting notes generation."""

    def __init__(
        self,
        *,
        env_dir: str | None = None,
        settings_store: SettingsStore | None = None,
        stt_factory: Callable[[TranscribeConfig, Callable[[str, Exception | None], None] | None], STTProvider]
        | None = None,
        translator_factory: Callable[..., TranslationProvider] | None = None,
        summarizer_factory: Callable[..., SummarizerProvider] | None = None,
        capture_factory: Callable[..., AudioCaptureBackend] | None = None,
    ) -> None:
        self._env_dir = env_dir
        self._settings_store = settings_store or SettingsStore(env_dir=env_dir)
        self._stt_factory = stt_factory or (
            lambda cfg, cb: create_stt_provider(cfg, on_fallback=cb)
        )
        self._translator_factory = translator_factory or create_translator
        self._summarizer_factory = summarizer_factory or create_summarizer
        self._capture_factory = capture_factory or create_capture_backend

        self._lock = threading.Lock()
        self._starting: bool = False
        self._streamer: RealtimeTranscriber | None = None
        self._translator: TranslationProvider | None = None
        self._summarizer: SummarizerProvider | None = None
        self._translation_executor: ThreadPoolExecutor | None = None
        self._enable_translation: bool = True
        self._target_language: str = DEFAULT_TARGET_LANGUAGE
        self._title: str = "Live Meeting"
        self._mode: str = "auto"
        self._source: CaptureSource = "mic"
        self._next_entry_id: int = 1
        self._entries: list[dict[str, Any]] = []
        self._translated_by_id: dict[int, TranslatedSegment] = {}
        self._last_transcript: TranscriptResult | None = None
        self._last_memo: MeetingMemo | None = None

        self._loop: asyncio.AbstractEventLoop | None = None
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()

    @property
    def is_active(self) -> bool:
        with self._lock:
            return self._streamer is not None and self._streamer.is_running

    def attach_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=200)
        self._subscribers.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscribers.discard(queue)

    def _broadcast(self, payload: dict[str, Any]) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return

        def _dispatch() -> None:
            for queue in list(self._subscribers):
                try:
                    queue.put_nowait(payload)
                except asyncio.QueueFull:
                    try:
                        queue.get_nowait()
                        queue.put_nowait(payload)
                    except (asyncio.QueueEmpty, asyncio.QueueFull) as exc:
                        logger.debug("Dropped stale WebSocket event on full queue: %s", exc)

        try:
            loop.call_soon_threadsafe(_dispatch)
        except RuntimeError as exc:
            logger.debug("Event loop closed before broadcasting event: %s", exc)

    def _run_translation_task(
        self,
        entry_id: int,
        segment: TranscriptSegment,
        translator: TranslationProvider,
        target_language: str,
    ) -> None:
        translated_text: str | None = None
        translation_provider: str | None = None
        try:
            t_seg = translator.translate_segment(segment, target_language=target_language)
            translated_text = t_seg.translated_text
            translation_provider = t_seg.provider
            with self._lock:
                self._translated_by_id[entry_id] = t_seg
                for entry in self._entries:
                    if entry["id"] == entry_id:
                        entry["translated_text"] = translated_text
                        entry["translation_provider"] = translation_provider
                        entry["translating"] = False
                        break
        except Exception as exc:
            logger.warning("Real-time translation failed (showing original only): %s", exc)
            with self._lock:
                for entry in self._entries:
                    if entry["id"] == entry_id:
                        entry["translating"] = False
                        break
            self._broadcast({"type": "notice", "message": f"Translation error/fallback: {exc}"})
            self._broadcast(
                {
                    "type": "translation",
                    "data": {
                        "id": entry_id,
                        "translated_text": None,
                        "translation_provider": None,
                        "translating": False,
                    },
                }
            )
            return

        self._broadcast(
            {
                "type": "translation",
                "data": {
                    "id": entry_id,
                    "translated_text": translated_text,
                    "translation_provider": translation_provider,
                    "translating": False,
                },
            }
        )

    def _handle_segment(self, event: RealtimeTranscriptEvent) -> None:
        segment: TranscriptSegment = event.segment
        with self._lock:
            entry_id = self._next_entry_id
            self._next_entry_id += 1
            should_translate = bool(self._enable_translation and self._translator is not None and segment.text)
            translator = self._translator
            executor = self._translation_executor
            target_language = self._target_language

            entry = {
                "id": entry_id,
                "segment": segment.to_dict(),
                "channel": event.channel,
                "translated_text": None,
                "translating": should_translate,
                "target_language": target_language if self._enable_translation else None,
                "stt_provider": event.provider,
                "translation_provider": None,
            }
            self._entries.append(entry)

        self._broadcast({"type": "segment", "data": entry})

        if should_translate and translator is not None:
            if executor is not None:
                try:
                    executor.submit(
                        self._run_translation_task,
                        entry_id,
                        segment,
                        translator,
                        target_language,
                    )
                    return
                except RuntimeError as exc:
                    logger.debug("Translation executor unavailable, running inline: %s", exc)
            self._run_translation_task(entry_id, segment, translator, target_language)

    def _handle_error(self, exc: Exception) -> None:
        self._broadcast({"type": "error", "message": str(exc)})

    def start_meeting(
        self,
        *,
        source: CaptureSource = "mic",
        language: str | None = None,
        target_language: str | None = None,
        mode: str | None = None,
        prefer: str | None = None,
        local_model: str | None = None,
        enable_translation: bool = True,
        title: str = "Live Meeting",
        mic_device: int | str | None = None,
        loopback_device: int | str | None = None,
    ) -> dict[str, Any]:
        """Start a live meeting session using persisted AppSettings and request overrides."""
        with self._lock:
            if self._starting or (self._streamer is not None and self._streamer.is_running):
                raise AudioCaptureError("A meeting session is already active. Stop it first.")
            self._starting = True

        try:
            settings: AppSettings = self._settings_store.load()
            eff_mode = mode or settings.mode
            eff_prefer = prefer or settings.prefer
            norm_lang = validate_language_code(language or settings.source_language, allow_auto=True)
            norm_target = validate_language_code(
                target_language or settings.target_language,
                allow_auto=False,
            )

            config = settings.to_transcribe_config(
                env_dir=self._env_dir,
                mode=eff_mode,
                prefer=eff_prefer,
                language=norm_lang,
                target_language=norm_target,
                local_model=local_model or settings.local_stt_model,
            )

            on_fallback = lambda reason, _: self._broadcast({"type": "notice", "message": f"Fallback: {reason}"})
            stt_provider = self._stt_factory(config, on_fallback)
            translator = (
                self._translator_factory(
                    mode=eff_mode,
                    prefer=eff_prefer,
                    env_dir=self._env_dir,
                    openai_model=settings.openai_translate_model,
                    ollama_base_url=settings.ollama_base_url,
                    ollama_model=settings.ollama_model,
                    on_fallback=on_fallback,
                )
                if enable_translation
                else None
            )
            summarizer = self._summarizer_factory(
                mode=eff_mode,
                prefer=eff_prefer,
                env_dir=self._env_dir,
                openai_model=settings.openai_summary_model,
                ollama_base_url=settings.ollama_base_url,
                ollama_model=settings.ollama_model,
                on_fallback=on_fallback,
            )
            capture_backend = self._capture_factory(
                source,
                mic_device=mic_device,
                loopback_device=loopback_device,
            )

            streamer = RealtimeTranscriber(
                capture_backend,
                stt_provider,
                language=norm_lang,
                vad_silence_seconds=settings.vad_silence_seconds,
                vad_max_utterance_seconds=settings.vad_max_utterance_seconds,
                on_segment=self._handle_segment,
                on_error=self._handle_error,
            )
            executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="audio2text-tr")
            with self._lock:
                self._streamer = streamer
                self._translator = translator
                self._summarizer = summarizer
                self._translation_executor = executor
                self._enable_translation = enable_translation
                self._target_language = norm_target
                self._title = title.strip() or "Live Meeting"
                self._mode = eff_mode
                self._source = source
                self._next_entry_id = 1
                self._entries = []
                self._translated_by_id = {}
                self._last_transcript = None
                self._last_memo = None

            try:
                streamer.start()
            except Exception:
                executor.shutdown(wait=False)
                with self._lock:
                    self._streamer = None
                    self._translation_executor = None
                raise
        finally:
            with self._lock:
                self._starting = False

        status_payload = {
            "active": True,
            "title": self._title,
            "source": source,
            "language": norm_lang,
            "target_language": norm_target,
            "mode": eff_mode,
            "enable_translation": enable_translation,
            "models": {
                "stt": stt_provider.model_name,
                "translate": translator.model_name if translator is not None else None,
                "summary": summarizer.model_name,
            },
        }
        self._broadcast({"type": "status", "data": status_payload})
        return status_payload

    def stop_meeting(self, *, generate_memo: bool = True) -> dict[str, Any]:
        """Stop the active meeting, wait for in-flight translations, and generate meeting notes."""
        with self._lock:
            streamer = self._streamer
            summarizer = self._summarizer
            executor = self._translation_executor
            title = self._title
            target_language = self._target_language

        if streamer is None:
            raise AudioCaptureError("No active meeting session to stop.")

        try:
            transcript = streamer.stop()
        finally:
            if executor is not None:
                executor.shutdown(wait=True)
            with self._lock:
                self._streamer = None
                self._translation_executor = None

        with self._lock:
            translated_segments = [
                self._translated_by_id[key]
                for key in sorted(self._translated_by_id.keys())
            ]
            self._last_transcript = transcript

        memo_dict: dict[str, Any] | None = None
        memo_error: str | None = None

        if generate_memo and summarizer is not None and (transcript.segments or transcript.text):
            try:
                memo = summarizer.summarize(
                    transcript,
                    target_language=target_language,
                    title=title,
                    translated_segments=translated_segments or None,
                )
                with self._lock:
                    self._last_memo = memo
                memo_dict = memo.to_dict()
            except (Audio2TextError, SummarizationError) as exc:
                memo_error = str(exc)
                logger.warning("Post-meeting notes generation failed: %s", exc)

        result_payload = {
            "active": False,
            "transcript": transcript.to_dict(),
            "memo": memo_dict,
            "memo_error": memo_error,
        }
        self._broadcast({"type": "stopped", "data": result_payload})
        return result_payload

    def reset_session(self) -> dict[str, Any]:
        """Clear accumulated captions, translations, and notes when idle."""
        with self._lock:
            if self._streamer is not None and self._streamer.is_running:
                raise AudioCaptureError(
                    "A meeting is currently in progress. Stop the meeting before resetting."
                )
            self._next_entry_id = 1
            self._entries = []
            self._translated_by_id = {}
            self._last_transcript = None
            self._last_memo = None

        state = self.get_state()
        self._broadcast({"type": "reset", "data": state})
        return state

    def get_state(self) -> dict[str, Any]:
        """Return current session state, captions, and meeting notes."""
        with self._lock:
            return {
                "active": self._streamer is not None and self._streamer.is_running,
                "title": self._title,
                "source": self._source,
                "mode": self._mode,
                "target_language": self._target_language,
                "enable_translation": self._enable_translation,
                "entries": list(self._entries),
                "transcript": self._last_transcript.to_dict() if self._last_transcript else None,
                "memo": self._last_memo.to_dict() if self._last_memo else None,
            }
