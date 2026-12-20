"""실시간 회의 세션 상태, 비동기 번역 파이프라인 및 WebSocket 브로드캐스트 관리 모듈.

STT 워커가 번역 API 응답을 기다리며 멈추지 않도록 원문을 먼저 즉시 브로드캐스트하고,
번역은 별도 스레드 풀에서 병렬 처리해 실시간 체감 지연을 최소화합니다.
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
    """실시간 회의 캡처·비동기 번역·미팅 메모 세션을 조율하는 독립 관리자."""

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
        self._streamer: RealtimeTranscriber | None = None
        self._translator: TranslationProvider | None = None
        self._summarizer: SummarizerProvider | None = None
        self._translation_executor: ThreadPoolExecutor | None = None
        self._enable_translation: bool = True
        self._target_language: str = DEFAULT_TARGET_LANGUAGE
        self._title: str = "실시간 회의"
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
                    except Exception:
                        pass

        try:
            loop.call_soon_threadsafe(_dispatch)
        except RuntimeError:
            pass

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
        except (ProviderError, TranslationError, OfflineFallbackError) as exc:
            logger.warning("실시간 번역 실패(원문만 표시): %s", exc)
            with self._lock:
                for entry in self._entries:
                    if entry["id"] == entry_id:
                        entry["translating"] = False
                        break
            self._broadcast({"type": "notice", "message": f"실시간 번역 폴백/오류: {exc}"})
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

        # 원문 세그먼트를 번역 완료 대기 없이 즉시 화면에 스트리밍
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
                except RuntimeError:
                    pass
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
        title: str = "실시간 회의",
        mic_device: int | str | None = None,
        loopback_device: int | str | None = None,
    ) -> dict[str, Any]:
        """저장된 AppSettings와 요청 옵션을 결합해 실시간 회의 세션을 시작합니다."""
        with self._lock:
            if self._streamer is not None and self._streamer.is_running:
                raise AudioCaptureError("이미 진행 중인 회의 세션이 있습니다. 먼저 종료하세요.")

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

        on_fallback = lambda reason, _: self._broadcast({"type": "notice", "message": f"폴백 전환: {reason}"})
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
            self._title = title.strip() or "실시간 회의"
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
        """진행 중인 회의를 종료하고 진행 중인 번역을 마무리한 뒤 미팅 메모를 생성합니다."""
        with self._lock:
            streamer = self._streamer
            summarizer = self._summarizer
            executor = self._translation_executor
            title = self._title
            target_language = self._target_language

        if streamer is None:
            raise AudioCaptureError("종료할 활성 회의 세션이 없습니다.")

        transcript = streamer.stop()
        if executor is not None:
            executor.shutdown(wait=True)

        with self._lock:
            translated_segments = [
                self._translated_by_id[key]
                for key in sorted(self._translated_by_id.keys())
            ]
            self._streamer = None
            self._translation_executor = None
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
                logger.warning("회의 종료 후 미팅 메모 생성 실패: %s", exc)

        result_payload = {
            "active": False,
            "transcript": transcript.to_dict(),
            "memo": memo_dict,
            "memo_error": memo_error,
        }
        self._broadcast({"type": "stopped", "data": result_payload})
        return result_payload

    def reset_session(self) -> dict[str, Any]:
        """비활성 상태에서 누적된 자막·번역·미팅 메모 세션을 초기화합니다."""
        with self._lock:
            if self._streamer is not None and self._streamer.is_running:
                raise AudioCaptureError(
                    "회의가 진행 중입니다. 먼저 회의를 종료한 뒤 화면을 초기화하세요."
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
        """현재 세션 상태와 누적된 자막/메모를 반환합니다."""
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
