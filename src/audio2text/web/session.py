"""Real-time meeting session manager, async translation pool, and WebSocket broadcaster.

Broadcasts transcribed segments immediately without waiting for translation, while
running translations concurrently on a dedicated thread pool to minimize latency.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from audio2text.config import DEFAULT_TARGET_LANGUAGE, TranscribeConfig, validate_language_code
from audio2text.exceptions import (
    Audio2TextError,
    AudioCaptureError,
    OfflineFallbackError,
    ProviderError,
    ProviderNotAvailableError,
    SummarizationError,
    TranslationError,
)
from audio2text.models import TranscriptResult, TranscriptSegment
from audio2text.providers import create_stt_provider
from audio2text.providers.base import STTProvider
from audio2text.realtime.base import AudioCaptureBackend
from audio2text.realtime.factory import CaptureSource, create_capture_backend
from audio2text.realtime.models import AudioChannel, RealtimeTranscriptEvent
from audio2text.realtime.openai_realtime import OpenAIRealtimeTranscriber
from audio2text.realtime.stream import RealtimeTranscriber
from audio2text.settings_store import AppSettings, SettingsStore
from audio2text.summarizer import SummarizerProvider, create_summarizer
from audio2text.summarizer.models import MeetingMemo
from audio2text.translator import TranslationProvider, create_translator
from audio2text.translator.models import TranslatedSegment

logger = logging.getLogger(__name__)

_TERMINAL_PUNCT = (".", "?", "!", "。", "？", "！")
_TRAILING_PUNCT = (",", "、", "，", "…", "...", "-", "—", ":", ";")
_EN_INCOMPLETE_ENDINGS: frozenset[str] = frozenset(
    {
        "and", "but", "or", "so", "because", "that", "which", "who", "if",
        "when", "while", "with", "for", "to", "of", "in", "on", "at",
        "the", "a", "an", "um", "uh", "like", "then",
    }
)
_KO_INCOMPLETE_SUFFIXES: tuple[str, ...] = (
    "는데", "은데", "ㄴ데", "해서", "하고", "니까", "으면", "지만", "면서",
    "에서", "으로", "때문에", "그리고", "그런데", "그래서", "하지만", "또는",
    "은", "는", "이", "가", "을", "를", "의", "도", "만", "와", "과",
)
_JA_INCOMPLETE_SUFFIXES: tuple[str, ...] = ("けど", "けれど", "ので", "から", "して", "て", "が", "は", "を", "に", "で", "と")
_ZH_INCOMPLETE_SUFFIXES: tuple[str, ...] = ("但是", "因为", "所以", "而且", "如果", "虽然", "和", "的")


def is_incomplete_utterance(text: str) -> bool:
    """Detect mid-sentence fragments from slow/pausing speakers that should merge with the next chunk."""
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    if cleaned.endswith(_TERMINAL_PUNCT):
        return False
    if cleaned.endswith(_TRAILING_PUNCT):
        return True

    tokens = cleaned.split()
    last_token = tokens[-1].lower().strip("\"'()[]") if tokens else ""
    if last_token in _EN_INCOMPLETE_ENDINGS:
        return True
    if cleaned.endswith(_KO_INCOMPLETE_SUFFIXES) and len(cleaned) >= 2:
        return True
    if cleaned.endswith(_JA_INCOMPLETE_SUFFIXES) and len(cleaned) >= 2:
        return True
    if cleaned.endswith(_ZH_INCOMPLETE_SUFFIXES) and len(cleaned) >= 2:
        return True
    return False


def _dedupe_join(parts: list[str]) -> str:
    """Join adjacent transcript fragments while stripping 1-2 duplicated overlap words at boundaries."""
    result_words: list[str] = []
    for raw in parts:
        words = raw.strip().split()
        if not words:
            continue
        if result_words:
            max_k = min(3, len(result_words), len(words))
            overlap = 0
            for k in range(max_k, 0, -1):
                if result_words[-k:] == words[:k]:
                    overlap = k
                    break
            words = words[overlap:]
        result_words.extend(words)
    return " ".join(result_words).strip()


class MeetingSessionManager:
    """Coordinates live audio capture, async translation, and meeting notes generation."""

    def __init__(
        self,
        *,
        env_dir: str | None = None,
        settings_store: SettingsStore | None = None,
        stt_factory: Callable[[TranscribeConfig], STTProvider] | None = None,
        translator_factory: Callable[..., TranslationProvider] | None = None,
        summarizer_factory: Callable[..., SummarizerProvider] | None = None,
        capture_factory: Callable[..., AudioCaptureBackend] | None = None,
    ) -> None:
        self._env_dir = env_dir
        self._settings_store = settings_store or SettingsStore(env_dir=env_dir)
        self._custom_stt_factory = stt_factory is not None
        self._stt_factory = stt_factory or create_stt_provider
        self._translator_factory = translator_factory or create_translator
        self._summarizer_factory = summarizer_factory or create_summarizer
        self._capture_factory = capture_factory or create_capture_backend

        self._lock = threading.Lock()
        self._starting: bool = False
        self._streamer: RealtimeTranscriber | OpenAIRealtimeTranscriber | None = None
        self._translator: TranslationProvider | None = None
        self._summarizer: SummarizerProvider | None = None
        self._translation_executor: ThreadPoolExecutor | None = None
        self._enable_translation: bool = True
        self._target_language: str = DEFAULT_TARGET_LANGUAGE
        self._title: str = "Live Meeting"
        self._note_template: str = "standard"
        self._mode: str = "auto"
        self._source: CaptureSource = "mic"
        self._next_entry_id: int = 1
        self._entries: list[dict[str, Any]] = []
        self._translated_by_id: dict[int, TranslatedSegment] = {}
        self._recent_context_by_channel: dict[str, list[tuple[str, str]]] = {}
        self._forced_split_chain_by_channel: dict[str, list[dict[str, Any]]] = {}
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
        *,
        channel: str = "mixed",
        context: list[tuple[str, str]] | None = None,
        refine_chain: list[dict[str, Any]] | None = None,
    ) -> None:
        translated_text: str | None = None
        translation_provider: str | None = None
        try:
            t_seg = translator.translate_segment(
                segment,
                target_language=target_language,
                context=context,
            )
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
                hist = self._recent_context_by_channel.setdefault(channel, [])
                hist.append((segment.text, translated_text))
                if len(hist) > 4:
                    del hist[:-4]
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

        # Pass 2: Run forced-split refinement asynchronously so it never blocks Pass 1 translations
        if refine_chain and len(refine_chain) >= 2:
            executor = self._translation_executor
            if executor is not None:
                try:
                    executor.submit(
                        self._run_refine_task,
                        refine_chain,
                        translator,
                        target_language,
                        channel,
                    )
                    return
                except RuntimeError as exc:
                    logger.debug("Executor unavailable for refinement, running inline: %s", exc)
            self._run_refine_task(refine_chain, translator, target_language, channel)

    def _run_refine_task(
        self,
        refine_chain: list[dict[str, Any]],
        translator: TranslationProvider,
        target_language: str,
        channel: str,
    ) -> None:
        """Merge and re-translate forced-split fragments into one coherent sentence."""
        try:
            segs: list[TranscriptSegment] = [item["segment"] for item in refine_chain]
            merged_text = _dedupe_join([s.text for s in segs if s.text.strip()])
            if not merged_text:
                return
            first_seg = segs[0]
            last_seg = segs[-1]
            merged_seg = TranscriptSegment(
                start=first_seg.start,
                end=max(first_seg.end, last_seg.end),
                text=merged_text,
                language=last_seg.language or first_seg.language,
                speaker=first_seg.speaker,
            )
            prior_ctx = refine_chain[0].get("prior_context") or None
            refined_t = translator.translate_segment(
                merged_seg,
                target_language=target_language,
                context=prior_ctx,
            )
            anchor_id = int(refine_chain[0]["id"])
            merged_ids = [int(item["id"]) for item in refine_chain[1:]]
            merged_id_set = set(merged_ids)

            with self._lock:
                for mid in merged_ids:
                    self._translated_by_id.pop(mid, None)
                self._translated_by_id[anchor_id] = refined_t

                new_entries: list[dict[str, Any]] = []
                for entry in self._entries:
                    if entry["id"] in merged_id_set:
                        continue
                    if entry["id"] == anchor_id:
                        entry["segment"] = merged_seg.to_dict()
                        entry["translated_text"] = refined_t.translated_text
                        entry["translation_provider"] = refined_t.provider
                        entry["translating"] = False
                        entry["refined"] = True
                    new_entries.append(entry)
                self._entries = new_entries

                hist = self._recent_context_by_channel.setdefault(channel, [])
                hist.append((merged_seg.text, refined_t.translated_text))
                if len(hist) > 4:
                    del hist[:-4]

            self._broadcast(
                {
                    "type": "refine",
                    "data": {
                        "anchor_id": anchor_id,
                        "merged_ids": merged_ids,
                        "segment": merged_seg.to_dict(),
                        "translated_text": refined_t.translated_text,
                        "translation_provider": refined_t.provider,
                        "refined": True,
                    },
                }
            )
        except Exception as exc:
            logger.debug("Forced-split sentence refinement skipped due to error: %s", exc)

    def _handle_segment(self, event: RealtimeTranscriptEvent) -> None:
        segment: TranscriptSegment = event.segment
        with self._lock:
            entry_id = self._next_entry_id
            self._next_entry_id += 1
            should_translate = bool(self._enable_translation and self._translator is not None and segment.text)
            translator = self._translator
            executor = self._translation_executor
            target_language = self._target_language
            context = list(self._recent_context_by_channel.get(event.channel, []))[-1:]

            refine_chain: list[dict[str, Any]] | None = None
            is_fragment = event.forced_split or is_incomplete_utterance(segment.text)
            if should_translate:
                now_wall = time.monotonic()
                chain = self._forced_split_chain_by_channel.setdefault(event.channel, [])
                # Discard stale fragments if > 10s passed without continuation
                if chain and (now_wall - float(chain[-1].get("wall_ts", now_wall))) > 10.0:
                    chain.clear()

                if is_fragment:
                    if not chain:
                        chain.append(
                            {
                                "id": entry_id,
                                "segment": segment,
                                "prior_context": list(context),
                                "wall_ts": now_wall,
                            }
                        )
                    else:
                        chain.append({"id": entry_id, "segment": segment, "wall_ts": now_wall})
                    if len(chain) >= 3:
                        refine_chain = list(chain)
                        chain.clear()
                elif chain:
                    chain.append({"id": entry_id, "segment": segment, "wall_ts": now_wall})
                    refine_chain = list(chain)
                    chain.clear()

            entry = {
                "id": entry_id,
                "segment": segment.to_dict(),
                "channel": event.channel,
                "translated_text": None,
                "translating": should_translate,
                "target_language": target_language if self._enable_translation else None,
                "stt_provider": event.provider,
                "translation_provider": None,
                "forced_split": event.forced_split,
                "refined": False,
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
                        channel=event.channel,
                        context=context,
                        refine_chain=refine_chain,
                    )
                    return
                except RuntimeError as exc:
                    logger.debug("Translation executor unavailable, running inline: %s", exc)
            self._run_translation_task(
                entry_id,
                segment,
                translator,
                target_language,
                channel=event.channel,
                context=context,
                refine_chain=refine_chain,
            )

    def _handle_partial(self, channel: AudioChannel, text: str) -> None:
        if text:
            self._broadcast({"type": "partial", "data": {"channel": channel, "text": text}})

    def _handle_level(self, channel: AudioChannel, level: float) -> None:
        self._broadcast({"type": "level", "data": {"channel": channel, "level": round(level, 3)}})

    def _handle_error(self, exc: Exception) -> None:
        self._broadcast({"type": "error", "message": str(exc)})

    def start_meeting(
        self,
        *,
        source: CaptureSource = "mic",
        language: str | None = None,
        target_language: str | None = None,
        enable_translation: bool = True,
        speaker_count: int = 1,
        vad_eagerness: str | None = None,
        title: str = "Live Meeting",
        note_template: str = "standard",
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
            norm_lang = validate_language_code(language or settings.source_language, allow_auto=True)
            norm_target = validate_language_code(
                target_language or settings.target_language,
                allow_auto=False,
            )

            config = settings.to_transcribe_config(
                env_dir=self._env_dir,
                language=norm_lang,
                target_language=norm_target,
            )

            stt_provider = self._stt_factory(config)
            translator = (
                self._translator_factory(
                    env_dir=self._env_dir,
                    openai_model=settings.openai_translate_model,
                )
                if enable_translation
                else None
            )
            summarizer = self._summarizer_factory(
                env_dir=self._env_dir,
                openai_model=settings.openai_summary_model,
            )
            capture_backend = self._capture_factory(
                source,
                mic_device=mic_device,
                loopback_device=loopback_device,
            )

            use_openai_realtime = not self._custom_stt_factory and bool(config.openai_api_key)

            resolved_eagerness = (
                vad_eagerness
                if vad_eagerness in {"auto", "low", "medium", "high"}
                else ("low" if speaker_count <= 1 else "auto" if speaker_count == 2 else "high")
            )

            streamer: RealtimeTranscriber | OpenAIRealtimeTranscriber
            if use_openai_realtime:
                streamer = OpenAIRealtimeTranscriber(
                    capture_backend,
                    api_key=config.openai_api_key,
                    model=config.openai_model,
                    language=norm_lang,
                    vad_eagerness=resolved_eagerness,
                    on_segment=self._handle_segment,
                    on_partial=self._handle_partial,
                    on_level=self._handle_level,
                    on_error=self._handle_error,
                )
            else:
                streamer = RealtimeTranscriber(
                    capture_backend,
                    stt_provider,
                    language=norm_lang,
                    vad_silence_seconds=settings.vad_silence_seconds,
                    vad_max_utterance_seconds=settings.vad_max_utterance_seconds,
                    on_segment=self._handle_segment,
                    on_level=self._handle_level,
                    on_error=self._handle_error,
                )

            executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="audio2text-tr")
            with self._lock:
                self._streamer = streamer
                self._translator = translator
                self._summarizer = summarizer
                self._translation_executor = executor
                self._enable_translation = enable_translation
                self._target_language = norm_target
                self._title = title.strip() or "Live Meeting"
                self._note_template = (note_template or "standard").strip() or "standard"
                self._mode = "openai"
                self._source = source
                self._next_entry_id = 1
                self._entries = []
                self._translated_by_id = {}
                self._recent_context_by_channel = {}
                self._forced_split_chain_by_channel = {}
                self._last_transcript = None
                self._last_memo = None

            try:
                streamer.start()
            except ProviderNotAvailableError as exc:
                if isinstance(streamer, OpenAIRealtimeTranscriber):
                    logger.warning("OpenAI Realtime WS unavailable, falling back to HTTP OpenAI STT: %s", exc)
                    self._broadcast(
                        {
                            "type": "notice",
                            "message": f"Realtime WebSocket unavailable; using HTTP STT ({exc})",
                        }
                    )
                    fallback_streamer = RealtimeTranscriber(
                        capture_backend,
                        stt_provider,
                        language=norm_lang,
                        vad_silence_seconds=settings.vad_silence_seconds,
                        vad_max_utterance_seconds=settings.vad_max_utterance_seconds,
                        on_segment=self._handle_segment,
                        on_level=self._handle_level,
                        on_error=self._handle_error,
                    )
                    with self._lock:
                        self._streamer = fallback_streamer
                    try:
                        fallback_streamer.start()
                    except Exception:
                        executor.shutdown(wait=False)
                        with self._lock:
                            self._streamer = None
                            self._translation_executor = None
                        raise
                else:
                    executor.shutdown(wait=False)
                    with self._lock:
                        self._streamer = None
                        self._translation_executor = None
                    raise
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
            "note_template": self._note_template,
            "source": source,
            "language": norm_lang,
            "target_language": norm_target,
            "mode": "openai",
            "enable_translation": enable_translation,
            "models": {
                "stt": stt_provider.model_name,
                "translate": translator.model_name if translator is not None else None,
                "summary": summarizer.model_name,
            },
        }
        self._broadcast({"type": "status", "data": status_payload})
        return status_payload

    def stop_meeting(
        self,
        *,
        generate_memo: bool = True,
        note_template: str | None = None,
    ) -> dict[str, Any]:
        """Stop the active meeting, wait for in-flight translations, and generate meeting notes."""
        with self._lock:
            streamer = self._streamer
            summarizer = self._summarizer
            executor = self._translation_executor
            title = self._title
            target_language = self._target_language
            resolved_template = (
                (note_template or "").strip() or self._note_template or "standard"
            )
            self._note_template = resolved_template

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
                    template=resolved_template,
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
                "note_template": self._note_template,
                "source": self._source,
                "mode": self._mode,
                "target_language": self._target_language,
                "enable_translation": self._enable_translation,
                "entries": list(self._entries),
                "transcript": self._last_transcript.to_dict() if self._last_transcript else None,
                "memo": self._last_memo.to_dict() if self._last_memo else None,
            }
