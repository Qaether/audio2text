"""실시간 오디오 캡처 + VAD + STT 통합 스트리밍 엔진 모듈.

오디오 캡처 백엔드와 STT 프로바이더를 의존성 주입으로 받아 채널별('me' / 'remote')
VAD 분할과 실시간 원문 세그먼트 스트리밍을 수행합니다.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable

import numpy as np

from audio2text.config import validate_language_code
from audio2text.exceptions import AudioCaptureError, ProviderError
from audio2text.models import TranscriptResult, TranscriptSegment
from audio2text.providers.base import STTProvider
from audio2text.realtime.base import AudioCaptureBackend
from audio2text.realtime.models import AudioChannel, RealtimeAudioChunk, RealtimeTranscriptEvent
from audio2text.realtime.vad import EnergyVAD

logger = logging.getLogger(__name__)


class RealtimeTranscriber:
    """실시간 음성 입력을 세그먼트 단위로 변환해 콜백으로 전달하는 스트리머."""

    def __init__(
        self,
        capture_backend: AudioCaptureBackend,
        stt_provider: STTProvider,
        *,
        language: str = "auto",
        vad_energy_threshold: float = 0.015,
        vad_min_speech_seconds: float = 0.25,
        vad_silence_seconds: float = 0.45,
        vad_max_utterance_seconds: float = 6.0,
        on_segment: Callable[[RealtimeTranscriptEvent], None] | None = None,
        on_error: Callable[[Exception], None] | None = None,
    ) -> None:
        self._capture = capture_backend
        self._stt = stt_provider
        self._language = validate_language_code(language, allow_auto=True)
        self._vad_params = {
            "energy_threshold": vad_energy_threshold,
            "min_speech_seconds": vad_min_speech_seconds,
            "silence_duration_seconds": vad_silence_seconds,
            "max_utterance_seconds": vad_max_utterance_seconds,
        }
        self._on_segment = on_segment
        self._on_error = on_error

        self._vads: dict[AudioChannel, EnergyVAD] = {}
        self._utterance_start: dict[AudioChannel, float] = {}
        self._work_queue: queue.Queue[tuple[AudioChannel, np.ndarray, int, float] | None] = queue.Queue()
        self._segments: list[TranscriptSegment] = []
        self._segments_lock = threading.Lock()
        self._detected_language: str = "unknown" if self._language == "auto" else self._language
        self._running = False
        self._worker_thread: threading.Thread | None = None
        self._session_start: float = 0.0
        self._last_timestamp: float = 0.0

    @property
    def is_running(self) -> bool:
        return self._running

    def _get_vad(self, channel: AudioChannel, sample_rate: int) -> EnergyVAD:
        vad = self._vads.get(channel)
        if vad is None or vad.sample_rate != sample_rate:
            vad = EnergyVAD(sample_rate=sample_rate, **self._vad_params)
            self._vads[channel] = vad
        return vad

    def _on_audio_chunk(self, chunk: RealtimeAudioChunk) -> None:
        vad = self._get_vad(chunk.channel, chunk.sample_rate)
        if chunk.channel not in self._utterance_start and EnergyVAD.compute_rms(chunk.samples) >= vad.energy_threshold:
            self._utterance_start[chunk.channel] = chunk.timestamp

        self._last_timestamp = max(self._last_timestamp, chunk.timestamp + chunk.duration)
        utterance = vad.push(chunk.samples)
        if utterance is not None:
            start_ts = self._utterance_start.pop(chunk.channel, max(0.0, chunk.timestamp))
            self._work_queue.put((chunk.channel, utterance, chunk.sample_rate, start_ts))

    def _process_utterance(
        self,
        channel: AudioChannel,
        samples: np.ndarray,
        sample_rate: int,
        start_offset: float,
    ) -> None:
        try:
            result = self._stt.transcribe_pcm(
                samples,
                sample_rate=sample_rate,
                language=self._language,
            )
        except ProviderError as exc:
            logger.warning("실시간 STT 발화 처리 오류: %s", exc)
            if self._on_error is not None:
                self._on_error(exc)
            return

        if result.language and result.language != "unknown":
            self._detected_language = result.language

        for seg in result.segments:
            if not seg.text:
                continue
            shifted = seg.shifted(start_offset)
            shifted.speaker = channel
            with self._segments_lock:
                self._segments.append(shifted)

            event = RealtimeTranscriptEvent(
                segment=shifted,
                channel=channel,
                is_final=True,
                provider=result.provider,
            )
            if self._on_segment is not None:
                try:
                    self._on_segment(event)
                except Exception as exc:
                    logger.exception("on_segment 콜백 실행 중 오류 발생: %s", exc)

    def _worker_loop(self) -> None:
        while True:
            item = self._work_queue.get()
            if item is None:
                self._work_queue.task_done()
                break
            channel, samples, sample_rate, start_offset = item
            try:
                self._process_utterance(channel, samples, sample_rate, start_offset)
            finally:
                self._work_queue.task_done()

    def start(self) -> None:
        """실시간 캡처 및 백그라운드 STT 워커를 시작합니다."""
        if self._running:
            return
        self._running = True
        self._session_start = time.monotonic()
        self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker_thread.start()
        try:
            self._capture.start(self._on_audio_chunk)
        except Exception as exc:
            self._running = False
            self._work_queue.put(None)
            if self._worker_thread is not None:
                self._worker_thread.join(timeout=2.0)
            raise AudioCaptureError(f"실시간 음성 인식을 시작하지 못했습니다: {exc}") from exc

    def stop(self) -> TranscriptResult:
        """캡처를 중단하고 남은 발화를 모두 처리한 뒤 전체 TranscriptResult를 반환합니다."""
        if self._running:
            self._capture.stop()
            # 채널별 잔여 VAD 버퍼 플러시
            for channel, vad in list(self._vads.items()):
                remaining = vad.flush()
                if remaining is not None:
                    start_ts = self._utterance_start.pop(channel, self._last_timestamp)
                    self._work_queue.put((channel, remaining, vad.sample_rate, start_ts))
            self._work_queue.put(None)
            if self._worker_thread is not None:
                self._worker_thread.join(timeout=30.0)
            self._running = False

        return self.get_transcript_result()

    def get_transcript_result(self) -> TranscriptResult:
        """현재까지 누적된 모든 세그먼트를 표준 TranscriptResult로 반환합니다."""
        with self._segments_lock:
            segments = sorted(self._segments, key=lambda seg: seg.start)
        duration = max(
            self._last_timestamp,
            segments[-1].end if segments else 0.0,
        )
        return TranscriptResult(
            text=" ".join(seg.text for seg in segments).strip(),
            segments=segments,
            language=self._detected_language,
            duration=round(duration, 3),
            provider=self._stt.name,
            model=self._stt.model_name,
            source_path=None,
        )
