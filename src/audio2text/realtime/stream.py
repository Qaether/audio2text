"""Real-time audio capture + VAD + STT streaming coordinator."""

from __future__ import annotations

import logging
import math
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
_REMOTE_LOOPBACK_ENERGY_THRESHOLD = 0.0004


def _normalize_utterance_for_stt(
    samples: np.ndarray,
    *,
    target_peak: float = 0.8,
    max_gain: float = 200.0,
) -> np.ndarray:
    """Apply bounded peak normalization (AGC) so low-volume Windows loopback/mic speech is crisp for STT."""
    if samples.size == 0:
        return samples
    arr = np.asarray(samples, dtype=np.float32)
    peak = float(np.max(np.abs(arr)))
    if peak <= 1e-4 or peak >= target_peak:
        return arr
    gain = min(max_gain, target_peak / peak)
    return np.clip(arr * gain, -1.0, 1.0).astype(np.float32)


class RealtimeTranscriber:
    """Streams live audio through per-channel VAD and an STTProvider."""

    def __init__(
        self,
        capture_backend: AudioCaptureBackend,
        stt_provider: STTProvider,
        *,
        language: str = "auto",
        vad_energy_threshold: float = 0.0004,
        vad_min_speech_seconds: float = 0.20,
        vad_silence_seconds: float = 0.45,
        vad_max_utterance_seconds: float = 6.0,
        vad_pre_roll_seconds: float = 0.20,
        vad_overlap_seconds: float = 0.15,
        on_segment: Callable[[RealtimeTranscriptEvent], None] | None = None,
        on_level: Callable[[AudioChannel, float], None] | None = None,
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
            "pre_roll_seconds": vad_pre_roll_seconds,
            "overlap_seconds": vad_overlap_seconds,
        }
        self._on_segment = on_segment
        self._on_level = on_level
        self._on_error = on_error
        self._last_level_emit: float = 0.0

        self._vads: dict[AudioChannel, EnergyVAD] = {}
        self._utterance_start: dict[AudioChannel, float] = {}
        self._last_prompt_by_channel: dict[AudioChannel, str] = {}
        self._work_queue: queue.Queue[tuple[AudioChannel, np.ndarray, int, float, bool] | None] = queue.Queue()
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
            params = dict(self._vad_params)
            if channel == "remote":
                # Digital loopback has a near-zero noise floor, but scales with OS speaker volume.
                params["energy_threshold"] = min(
                    params["energy_threshold"],
                    _REMOTE_LOOPBACK_ENERGY_THRESHOLD,
                )
            vad = EnergyVAD(sample_rate=sample_rate, **params)
            self._vads[channel] = vad
        return vad

    def _on_audio_chunk(self, chunk: RealtimeAudioChunk) -> None:
        if self._on_level is not None:
            now = time.monotonic()
            if (now - self._last_level_emit) >= 0.12:
                self._last_level_emit = now
                rms = EnergyVAD.compute_rms(chunk.samples)
                level = 0.0 if rms <= 1e-5 else max(0.0, min(1.0, (20.0 * math.log10(rms) + 60.0) / 54.0))
                try:
                    self._on_level(chunk.channel, level)
                except Exception as exc:
                    logger.debug("Error in on_level callback: %s", exc)
        vad = self._get_vad(chunk.channel, chunk.sample_rate)
        if chunk.channel not in self._utterance_start and EnergyVAD.compute_rms(chunk.samples) >= vad.energy_threshold:
            self._utterance_start[chunk.channel] = chunk.timestamp

        self._last_timestamp = max(self._last_timestamp, chunk.timestamp + chunk.duration)
        utterance = vad.push(chunk.samples)
        if utterance is not None:
            start_ts = self._utterance_start.pop(chunk.channel, max(0.0, chunk.timestamp))
            self._work_queue.put(
                (chunk.channel, utterance, chunk.sample_rate, start_ts, vad.last_flush_was_forced)
            )

    def _process_utterance(
        self,
        channel: AudioChannel,
        samples: np.ndarray,
        sample_rate: int,
        start_offset: float,
        forced_split: bool = False,
    ) -> None:
        normalized_samples = _normalize_utterance_for_stt(samples)
        prev_prompt = self._last_prompt_by_channel.get(channel)
        try:
            result = self._stt.transcribe_pcm(
                normalized_samples,
                sample_rate=sample_rate,
                language=self._language,
                prompt=prev_prompt,
            )
        except ProviderError as exc:
            logger.warning("Real-time STT error: %s", exc)
            if self._on_error is not None:
                self._on_error(exc)
            return

        if result.text:
            self._last_prompt_by_channel[channel] = result.text[-40:].strip()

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
                forced_split=forced_split,
            )
            if self._on_segment is not None:
                try:
                    self._on_segment(event)
                except Exception as exc:
                    logger.exception("Error in on_segment callback: %s", exc)

    def _worker_loop(self) -> None:
        while True:
            item = self._work_queue.get()
            if item is None:
                self._work_queue.task_done()
                break
            channel, samples, sample_rate, start_offset, forced_split = item
            try:
                self._process_utterance(channel, samples, sample_rate, start_offset, forced_split)
            finally:
                self._work_queue.task_done()

    def start(self) -> None:
        """Start audio capture and the background STT worker."""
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
            raise AudioCaptureError(f"Failed to start real-time transcription: {exc}") from exc

    def stop(self) -> TranscriptResult:
        """Stop capture, flush buffered speech, and return the accumulated TranscriptResult."""
        if self._running:
            self._capture.stop()
            for channel, vad in list(self._vads.items()):
                remaining = vad.flush()
                if remaining is not None:
                    start_ts = self._utterance_start.pop(channel, self._last_timestamp)
                    self._work_queue.put((channel, remaining, vad.sample_rate, start_ts, False))
            self._work_queue.put(None)
            if self._worker_thread is not None:
                self._worker_thread.join(timeout=30.0)
            self._running = False

        return self.get_transcript_result()

    def get_transcript_result(self) -> TranscriptResult:
        """Return all accumulated segments as a standard TranscriptResult."""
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
