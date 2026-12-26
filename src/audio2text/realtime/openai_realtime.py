"""True low-latency streaming STT over OpenAI Realtime Transcription WebSocket.

Streams continuous 24 kHz PCM16 audio to `wss://api.openai.com/v1/realtime?intent=transcription`
using OpenAI's server-side Semantic VAD so sentences split naturally at semantic boundaries
without 6-second hard cuts, emitting live partial deltas (~300-500 ms) and clean final segments.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import math
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from audio2text.config import validate_language_code
from audio2text.exceptions import AudioCaptureError, ProviderNotAvailableError
from audio2text.models import TranscriptResult, TranscriptSegment
from audio2text.realtime.base import AudioCaptureBackend
from audio2text.realtime.models import AudioChannel, RealtimeAudioChunk, RealtimeTranscriptEvent

logger = logging.getLogger(__name__)

OPENAI_REALTIME_TRANSCRIPTION_URL = "wss://api.openai.com/v1/realtime?intent=transcription"
_REALTIME_SAMPLE_RATE = 24000
_CLAUSE_ENDINGS: tuple[str, ...] = (".", "?", "!", "。", "？", "！")


def _has_clause_boundary(text: str) -> bool:
    """Return True if streaming partial text ends at a clean sentence/clause boundary."""
    stripped = text.strip()
    return bool(stripped) and stripped.endswith(_CLAUSE_ENDINGS)


def _rms_to_meter_level(samples: np.ndarray) -> float:
    """Map PCM RMS amplitude to a perceptually smooth [0.0, 1.0] meter level (-60 to -6 dBFS)."""
    if samples.size == 0:
        return 0.0
    rms = float(np.sqrt(np.mean(samples * samples)))
    if rms <= 1e-5:
        return 0.0
    db = 20.0 * math.log10(rms)
    return max(0.0, min(1.0, (db + 60.0) / 54.0))


def _resample_to_24k(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Resample mono float32 PCM to 24 kHz cleanly (2:1 boxcar decimation for 48 kHz)."""
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if sample_rate == _REALTIME_SAMPLE_RATE or arr.size == 0:
        return arr
    if sample_rate == 48000:
        usable = (arr.size // 2) * 2
        if usable > 0:
            return arr[:usable].reshape(-1, 2).mean(axis=1).astype(np.float32)
    target_len = max(1, int(round(arr.size * _REALTIME_SAMPLE_RATE / float(sample_rate))))
    x_old = np.linspace(0.0, 1.0, arr.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, target_len, endpoint=False)
    return np.interp(x_new, x_old, arr).astype(np.float32)


def _float32_to_pcm16_b64(samples: np.ndarray) -> str:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype("<i2")
    return base64.b64encode(pcm16.tobytes()).decode("ascii")


def _build_transcription_session_update(
    *,
    model: str,
    language: str,
    vad_eagerness: str = "auto",
) -> dict[str, Any]:
    """Build the OpenAI Realtime `session.update` payload for transcription-only mode."""
    transcription_cfg: dict[str, Any] = {"model": model}
    if language != "auto":
        transcription_cfg["language"] = language

    eagerness = vad_eagerness if vad_eagerness in {"auto", "low", "medium", "high"} else "auto"

    # `gpt-live-transcribe` processes streaming turns natively (turn_detection=None);
    # `gpt-transcribe` / `gpt-4o-transcribe` use semantic_vad for natural sentence boundaries.
    lower_model = model.strip().lower()
    turn_detection: dict[str, Any] | None = (
        None if "live-transcribe" in lower_model else {"type": "semantic_vad", "eagerness": eagerness}
    )

    return {
        "type": "session.update",
        "session": {
            "type": "transcription",
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": _REALTIME_SAMPLE_RATE},
                    "transcription": transcription_cfg,
                    "turn_detection": turn_detection,
                }
            },
        },
    }


class OpenAIRealtimeTranscriber:
    """Real-time WebSocket streaming transcriber matching the RealtimeTranscriber interface."""

    def __init__(
        self,
        capture_backend: AudioCaptureBackend,
        *,
        api_key: str | None,
        model: str = "gpt-transcribe",
        language: str = "auto",
        vad_eagerness: str = "auto",
        early_commit_clause_seconds: float = 7.0,
        max_continuous_seconds: float = 12.0,
        on_segment: Callable[[RealtimeTranscriptEvent], None] | None = None,
        on_partial: Callable[[AudioChannel, str], None] | None = None,
        on_level: Callable[[AudioChannel, float], None] | None = None,
        on_error: Callable[[Exception], None] | None = None,
        connect_timeout: float = 6.0,
        ws_connect: Callable[..., Any] | None = None,
    ) -> None:
        self._capture = capture_backend
        self._api_key = (api_key or "").strip() or None
        self._model = model
        self._language = validate_language_code(language, allow_auto=True)
        self._vad_eagerness = vad_eagerness if vad_eagerness in {"auto", "low", "medium", "high"} else "auto"
        self._early_commit_clause_seconds = max(2.0, early_commit_clause_seconds)
        self._max_continuous_seconds = max(self._early_commit_clause_seconds + 1.0, max_continuous_seconds)
        self._on_segment = on_segment
        self._on_partial = on_partial
        self._on_level = on_level
        self._on_error = on_error
        self._last_level_emit: float = 0.0
        self._connect_timeout = connect_timeout
        self._ws_connect = ws_connect

        self._running = False
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()
        self._startup_error: Exception | None = None
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._audio_queue: asyncio.Queue[tuple[AudioChannel, str, float] | None] | None = None

        self._segments: list[TranscriptSegment] = []
        self._segments_lock = threading.Lock()
        self._detected_language: str = "unknown" if self._language == "auto" else self._language
        self._session_start: float = 0.0
        self._last_timestamp: float = 0.0
        self._gain_envelope: dict[AudioChannel, float] = {}
        self._current_gain: dict[AudioChannel, float] = {}
        self._last_remote_active: float = 0.0
        self._last_me_active: float = 0.0
        self._active_channel: AudioChannel = "me"
        self._flush_requested: bool = False

    @property
    def is_running(self) -> bool:
        return self._running

    def _apply_smooth_agc(self, channel: AudioChannel, samples: np.ndarray) -> np.ndarray:
        """Peak-limited RMS AGC: keeps normal audio at 1.0x and cleanly lifts quiet laptop mics."""
        if samples.size == 0:
            return samples
        peak = float(np.max(np.abs(samples)))
        rms = float(np.sqrt(np.mean(samples * samples)))
        if peak < 1e-5:
            return samples

        # Track slow speech RMS envelope (only update on non-silent audio)
        prev_rms = self._gain_envelope.get(channel, 0.0)
        if rms >= 0.00025:
            env_rms = rms if prev_rms <= 0.0 else (prev_rms * 0.88 + rms * 0.12)
            self._gain_envelope[channel] = env_rms
        else:
            env_rms = prev_rms

        if env_rms >= 0.035 or env_rms < 0.00025:
            target_gain = 1.0
        else:
            # Target crisp -24 dBFS (rms=0.06) for quiet laptop mics without losing bit depth
            target_gain = min(50.0, 0.06 / env_rms)

        # Hard peak ceiling (0.75) guarantees zero clipping even on sudden loud speech
        max_safe_gain = 0.75 / peak
        prev_gain = min(self._current_gain.get(channel, 1.0), max_safe_gain)
        next_gain = min(prev_gain * 0.7 + target_gain * 0.3, max_safe_gain)
        self._current_gain[channel] = next_gain

        if abs(prev_gain - 1.0) < 1e-3 and abs(next_gain - 1.0) < 1e-3:
            return samples
        ramp = np.linspace(prev_gain, next_gain, samples.size, dtype=np.float32)
        return np.clip(samples * ramp, -1.0, 1.0).astype(np.float32)

    def _on_audio_chunk(self, chunk: RealtimeAudioChunk) -> None:
        if not self._running:
            return
        now = time.monotonic()
        self._last_timestamp = max(self._last_timestamp, chunk.timestamp + chunk.duration)
        peak = float(np.max(np.abs(chunk.samples))) if chunk.samples.size else 0.0

        # Prevent DualChannelCapture from doubling the Realtime API audio clock,
        # while STILL sending silence frames for the active channel so semantic_vad detects pauses!
        if chunk.channel == "remote":
            if peak >= 1e-6:
                self._last_remote_active = now
            elif (now - self._last_me_active) < 0.35:
                # Mic is actively streaming; suppress loopback silence heartbeat to keep 1x clock
                return
        elif chunk.channel == "me":
            if peak >= 0.001:
                self._last_me_active = now
            if (now - self._last_remote_active) < 0.35 and peak < 0.003:
                return

        boosted = self._apply_smooth_agc(chunk.channel, chunk.samples)
        if self._on_level is not None and (now - self._last_level_emit) >= 0.12:
            self._last_level_emit = now
            try:
                self._on_level(chunk.channel, _rms_to_meter_level(boosted))
            except Exception as exc:
                logger.debug("Error in on_level callback: %s", exc)
        pcm_24k = _resample_to_24k(boosted, chunk.sample_rate)
        b64 = _float32_to_pcm16_b64(pcm_24k)
        loop = self._loop
        audio_q = self._audio_queue
        if loop is not None and not loop.is_closed() and audio_q is not None:
            chunk_ms = float(pcm_24k.size) / float(_REALTIME_SAMPLE_RATE) * 1000.0

            def _enqueue() -> None:
                try:
                    audio_q.put_nowait((chunk.channel, b64, chunk_ms))
                except asyncio.QueueFull:
                    try:
                        audio_q.get_nowait()
                        audio_q.put_nowait((chunk.channel, b64, chunk_ms))
                    except (asyncio.QueueEmpty, asyncio.QueueFull) as exc:
                        logger.debug("Dropped stale realtime audio frame on full queue: %s", exc)

            try:
                loop.call_soon_threadsafe(_enqueue)
            except RuntimeError as exc:
                logger.debug("Realtime audio loop closed before enqueue: %s", exc)

    async def _run_ws_session(self) -> None:
        if not self._api_key:
            self._startup_error = ProviderNotAvailableError("OPENAI_API_KEY is not set for Realtime API.")
            self._ready_event.set()
            return

        if self._ws_connect is None:
            try:
                import websockets
            except ImportError as exc:
                self._startup_error = ProviderNotAvailableError(
                    "'websockets' package is not installed for OpenAI Realtime API."
                )
                self._ready_event.set()
                return
            connector = websockets.connect
        else:
            connector = self._ws_connect

        headers = {"Authorization": f"Bearer {self._api_key}"}
        try:
            ws_cm = connector(
                OPENAI_REALTIME_TRANSCRIPTION_URL,
                additional_headers=headers,
                open_timeout=self._connect_timeout,
            )
        except TypeError:
            ws_cm = connector(OPENAI_REALTIME_TRANSCRIPTION_URL, headers=headers)

        try:
            async with ws_cm as ws:
                created_raw = await asyncio.wait_for(ws.recv(), timeout=self._connect_timeout)
                created = json.loads(created_raw)
                if created.get("type") == "error":
                    raise ProviderNotAvailableError(
                        f"OpenAI Realtime error: {created.get('error', {}).get('message', created)}"
                    )

                update_payload = _build_transcription_session_update(
                    model=self._model,
                    language=self._language,
                    vad_eagerness=self._vad_eagerness,
                )
                await ws.send(json.dumps(update_payload))
                updated_raw = await asyncio.wait_for(ws.recv(), timeout=self._connect_timeout)
                updated = json.loads(updated_raw)
                if updated.get("type") == "error":
                    raise ProviderNotAvailableError(
                        f"OpenAI Realtime session.update rejected: {updated.get('error', {}).get('message', updated)}"
                    )

                self._ready_event.set()

                partial_by_item: dict[str, str] = {}
                turn_start_ts: float = 0.0
                speech_started_wall: float | None = None
                last_commit_wall: float = 0.0
                uncommitted_audio_ms: float = 0.0
                forced_commit_pending: bool = False

                async def _maybe_early_commit(partial_text: str = "") -> None:
                    nonlocal speech_started_wall, last_commit_wall, uncommitted_audio_ms, forced_commit_pending
                    if speech_started_wall is None or uncommitted_audio_ms < 500.0:
                        return
                    now = time.monotonic()
                    elapsed = now - speech_started_wall
                    if (now - last_commit_wall) < 2.5:
                        return
                    hit_clause = (
                        elapsed >= self._early_commit_clause_seconds
                        and _has_clause_boundary(partial_text)
                    )
                    hit_ceiling = elapsed >= self._max_continuous_seconds
                    if hit_clause or hit_ceiling:
                        last_commit_wall = now
                        speech_started_wall = None
                        uncommitted_audio_ms = 0.0
                        forced_commit_pending = hit_ceiling and not hit_clause
                        try:
                            await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
                        except Exception as exc:
                            logger.debug("Early commit send skipped: %s", exc)

                async def _sender() -> None:
                    nonlocal uncommitted_audio_ms
                    assert self._audio_queue is not None
                    while True:
                        item = await self._audio_queue.get()
                        if item is None:
                            # Commit any remaining audio on stop() so the final sentence is never lost
                            if uncommitted_audio_ms >= 100.0:
                                uncommitted_audio_ms = 0.0
                                try:
                                    await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
                                except Exception as exc:
                                    logger.debug("Final stop commit skipped: %s", exc)
                            break
                        channel, b64_audio, chunk_ms = item
                        self._active_channel = channel
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "input_audio_buffer.append",
                                    "audio": b64_audio,
                                }
                            )
                        )
                        uncommitted_audio_ms += chunk_ms
                        await _maybe_early_commit()

                async def _receiver() -> None:
                    nonlocal turn_start_ts, speech_started_wall, uncommitted_audio_ms, forced_commit_pending
                    async for raw_msg in ws:
                        if self._stop_event.is_set() and not self._flush_requested:
                            break
                        try:
                            ev = json.loads(raw_msg)
                        except json.JSONDecodeError:
                            continue
                        ev_type = ev.get("type", "")

                        if ev_type == "input_audio_buffer.speech_started":
                            turn_start_ts = round(max(0.0, time.monotonic() - self._session_start), 3)
                            speech_started_wall = time.monotonic()
                        elif ev_type in ("input_audio_buffer.committed", "input_audio_buffer.speech_stopped"):
                            uncommitted_audio_ms = 0.0
                            speech_started_wall = None
                        elif ev_type == "conversation.item.input_audio_transcription.delta":
                            item_id = str(ev.get("item_id") or "default")
                            delta = str(ev.get("delta") or "")
                            if delta:
                                if speech_started_wall is None:
                                    speech_started_wall = time.monotonic()
                                partial_by_item[item_id] = partial_by_item.get(item_id, "") + delta
                                current_partial = partial_by_item[item_id].strip()
                                if self._on_partial is not None:
                                    try:
                                        self._on_partial(self._active_channel, current_partial)
                                    except Exception:
                                        logger.exception("Error in on_partial callback")
                                await _maybe_early_commit(current_partial)
                        elif ev_type == "conversation.item.input_audio_transcription.completed":
                            item_id = str(ev.get("item_id") or "default")
                            partial_by_item.pop(item_id, None)
                            speech_started_wall = None
                            was_forced = forced_commit_pending
                            forced_commit_pending = False
                            text = str(ev.get("transcript") or "").strip()
                            if not text:
                                continue
                            end_ts = round(max(turn_start_ts + 0.1, time.monotonic() - self._session_start), 3)
                            start_ts = round(min(turn_start_ts, end_ts), 3)
                            turn_start_ts = end_ts
                            seg_lang = None if self._language == "auto" else self._language
                            seg = TranscriptSegment(
                                start=start_ts,
                                end=end_ts,
                                text=text,
                                language=seg_lang,
                                speaker=self._active_channel,
                            )
                            with self._segments_lock:
                                self._segments.append(seg)
                            if self._on_segment is not None:
                                try:
                                    self._on_segment(
                                        RealtimeTranscriptEvent(
                                            segment=seg,
                                            channel=self._active_channel,
                                            is_final=True,
                                            provider="cloud:openai-realtime",
                                            forced_split=was_forced,
                                        )
                                    )
                                except Exception:
                                    logger.exception("Error in on_segment callback")
                        elif ev_type == "error":
                            err_msg = str(ev.get("error", {}).get("message", ev))
                            if "buffer too small" in err_msg.lower():
                                logger.debug("Ignoring benign concurrent commit race: %s", err_msg)
                                continue
                            logger.warning("OpenAI Realtime stream error: %s", err_msg)
                            if self._on_error is not None:
                                self._on_error(ProviderNotAvailableError(f"OpenAI Realtime error: {err_msg}"))

                sender_task = asyncio.create_task(_sender())
                receiver_task = asyncio.create_task(_receiver())
                done, pending = await asyncio.wait(
                    {sender_task, receiver_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                # If sender finished (stop() requested), give receiver a short grace window for the final transcript
                if sender_task in done and receiver_task in pending:
                    try:
                        await asyncio.wait_for(asyncio.shield(receiver_task), timeout=2.0)
                    except (asyncio.TimeoutError, Exception) as exc:
                        logger.debug("Final Realtime transcript grace window ended: %s", exc)
                    try:
                        await ws.close()
                    except Exception as exc:
                        logger.debug("Error closing Realtime WebSocket after grace window: %s", exc)
                for task in pending:
                    task.cancel()
                for task in done:
                    if not task.cancelled() and task.exception() is not None:
                        logger.debug("OpenAI Realtime task ended with error: %s", task.exception())
        except ProviderNotAvailableError as exc:
            if not self._ready_event.is_set():
                self._startup_error = exc
                self._ready_event.set()
            elif self._on_error is not None and not self._stop_event.is_set():
                self._on_error(exc)
        except Exception as exc:
            wrapped = ProviderNotAvailableError(f"OpenAI Realtime WebSocket connection failed: {exc}")
            if not self._ready_event.is_set():
                self._startup_error = wrapped
                self._ready_event.set()
            elif self._on_error is not None and not self._stop_event.is_set():
                self._on_error(wrapped)

    def _thread_main(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        self._audio_queue = asyncio.Queue(maxsize=150)
        try:
            loop.run_until_complete(self._run_ws_session())
        finally:
            try:
                loop.close()
            except Exception as exc:
                logger.debug("Error closing OpenAI Realtime event loop: %s", exc)
            self._loop = None
            self._audio_queue = None

    def start(self) -> None:
        """Connect to OpenAI Realtime API and start streaming live audio."""
        if self._running:
            return
        self._stop_event.clear()
        self._ready_event.clear()
        self._startup_error = None
        self._session_start = time.monotonic()

        self._thread = threading.Thread(
            target=self._thread_main,
            daemon=True,
            name="audio2text-openai-rt",
        )
        self._thread.start()

        if not self._ready_event.wait(timeout=self._connect_timeout + 1.0):
            self._stop_event.set()
            raise ProviderNotAvailableError("Timed out connecting to OpenAI Realtime Transcription API.")
        if self._startup_error is not None:
            self._stop_event.set()
            raise self._startup_error

        self._running = True
        try:
            self._capture.start(self._on_audio_chunk)
        except Exception as exc:
            self._running = False
            self.stop()
            raise AudioCaptureError(f"Failed to start audio capture for Realtime API: {exc}") from exc

    def stop(self) -> TranscriptResult:
        """Stop audio capture, flush final Realtime transcript, and return accumulated TranscriptResult."""
        self._flush_requested = True
        self._stop_event.set()
        if self._running:
            try:
                self._capture.stop()
            finally:
                self._running = False

        loop = self._loop
        audio_q = self._audio_queue
        if loop is not None and not loop.is_closed() and audio_q is not None:
            try:
                loop.call_soon_threadsafe(audio_q.put_nowait, None)
            except (RuntimeError, asyncio.QueueFull) as exc:
                logger.debug("Realtime stop sentinel skipped: %s", exc)

        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=4.0)
        self._flush_requested = False
        self._thread = None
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
            provider="cloud:openai-realtime",
            model=self._model,
            source_path=None,
        )
