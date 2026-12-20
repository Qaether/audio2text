"""실시간 오디오 캡처 추상 인터페이스 및 테스트/리플레이용 합성 백엔드."""

from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path

import numpy as np

from audio2text.audio.loader import AudioLoader
from audio2text.exceptions import AudioCaptureError, AudioLoadError
from audio2text.realtime.models import AudioChannel, AudioDeviceInfo, RealtimeAudioChunk

ChunkCallback = Callable[[RealtimeAudioChunk], None]


class AudioCaptureBackend(ABC):
    """OS별 오디오 입력 백엔드의 공통 추상 인터페이스."""

    @property
    @abstractmethod
    def is_running(self) -> bool:
        """현재 캡처 스트림이 실행 중인지 여부."""

    @abstractmethod
    def list_devices(self) -> list[AudioDeviceInfo]:
        """현재 백엔드에서 사용 가능한 오디오 장치 목록을 반환합니다."""

    @abstractmethod
    def start(self, callback: ChunkCallback) -> None:
        """오디오 캡처를 시작하고 프레임 수신 시 callback을 호출합니다."""

    @abstractmethod
    def stop(self) -> None:
        """오디오 캡처를 안전하게 중지합니다."""


class DualChannelCapture(AudioCaptureBackend):
    """두 개의 캡처 백엔드(예: 마이크 'me' + 시스템 루프백 'remote')를 동시 실행하는 합성기."""

    def __init__(self, backends: list[AudioCaptureBackend]) -> None:
        if not backends:
            raise AudioCaptureError("최소 1개 이상의 캡처 백엔드가 필요합니다.")
        self._backends = backends
        self._running = False

    @property
    def is_running(self) -> bool:
        return self._running

    def list_devices(self) -> list[AudioDeviceInfo]:
        devices: list[AudioDeviceInfo] = []
        for backend in self._backends:
            devices.extend(backend.list_devices())
        return devices

    def start(self, callback: ChunkCallback) -> None:
        if self._running:
            return
        started: list[AudioCaptureBackend] = []
        try:
            for backend in self._backends:
                backend.start(callback)
                started.append(backend)
            self._running = True
        except Exception as exc:
            for backend in started:
                try:
                    backend.stop()
                except Exception:
                    pass
            raise AudioCaptureError(f"다중 채널 캡처 시작에 실패했습니다: {exc}") from exc

    def stop(self) -> None:
        errors: list[Exception] = []
        for backend in self._backends:
            try:
                backend.stop()
            except Exception as exc:
                errors.append(exc)
        self._running = False
        if errors:
            raise AudioCaptureError(f"캡처 중지 중 오류가 발생했습니다: {errors[0]}") from errors[0]


class SyntheticCaptureBackend(AudioCaptureBackend):
    """단위 테스트 및 오디오 파일 실시간 시뮬레이션용 캡처 백엔드."""

    def __init__(
        self,
        *,
        chunks: list[RealtimeAudioChunk] | None = None,
        sample_rate: int = 16000,
        channel: AudioChannel = "me",
        interval_seconds: float = 0.0,
    ) -> None:
        self._chunks = list(chunks or [])
        self._sample_rate = sample_rate
        self._channel = channel
        self._interval_seconds = max(0.0, interval_seconds)
        self._running = False
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    @classmethod
    def from_audio_file(
        cls,
        audio_path: str | Path,
        *,
        sample_rate: int = 16000,
        frame_duration_seconds: float = 0.25,
        channel: AudioChannel = "remote",
        realtime_pace: bool = False,
    ) -> SyntheticCaptureBackend:
        """오디오 파일을 읽어 실시간 프레임 스트림으로 재생하는 백엔드를 생성합니다."""
        try:
            samples, _ = AudioLoader(target_sample_rate=sample_rate).load_pcm(
                audio_path,
                sample_rate=sample_rate,
            )
        except AudioLoadError as exc:
            raise AudioCaptureError(f"시뮬레이션용 오디오 로드에 실패했습니다: {exc}") from exc

        frame_size = max(1, int(sample_rate * frame_duration_seconds))
        chunks: list[RealtimeAudioChunk] = []
        for offset in range(0, samples.size, frame_size):
            frame = samples[offset : offset + frame_size]
            chunks.append(
                RealtimeAudioChunk(
                    samples=frame,
                    sample_rate=sample_rate,
                    timestamp=offset / float(sample_rate),
                    channel=channel,
                )
            )
        return cls(
            chunks=chunks,
            sample_rate=sample_rate,
            channel=channel,
            interval_seconds=frame_duration_seconds if realtime_pace else 0.0,
        )

    @property
    def is_running(self) -> bool:
        return self._running

    def list_devices(self) -> list[AudioDeviceInfo]:
        return [
            AudioDeviceInfo(
                id="synthetic-0",
                name="Synthetic Capture Device",
                channels=1,
                sample_rate=self._sample_rate,
                is_loopback=self._channel == "remote",
                is_default=True,
                backend="synthetic",
            )
        ]

    def start(self, callback: ChunkCallback) -> None:
        if self._running:
            return
        self._stop_event.clear()
        self._running = True

        def _worker() -> None:
            try:
                for chunk in self._chunks:
                    if self._stop_event.is_set():
                        break
                    callback(chunk)
                    if self._interval_seconds > 0:
                        time.sleep(self._interval_seconds)
            finally:
                self._running = False

        self._thread = threading.Thread(target=_worker, daemon=True)
        self._thread.start()

    def join(self, timeout: float | None = None) -> None:
        """시뮬레이션 스레드가 완료될 때까지 대기합니다."""
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._running = False
