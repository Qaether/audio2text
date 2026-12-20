"""PyAV 기반 오디오/영상 파일 검증, 디코딩 및 WAV 정규화 모듈.

시스템 ffmpeg 설치 없이 mp3, wav, m4a, flac, ogg, webm, mp4 등의 파일을
직접 디코딩하여 16kHz 모노 PCM 또는 WAV로 변환합니다.
"""

from __future__ import annotations

import wave
from pathlib import Path

import av
import numpy as np

from audio2text.exceptions import AudioLoadError
from audio2text.models import AudioInfo

SUPPORTED_AUDIO_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".wav",
        ".mp3",
        ".m4a",
        ".flac",
        ".ogg",
        ".opus",
        ".webm",
        ".aac",
        ".wma",
        ".mp4",
        ".mkv",
        ".mov",
    }
)


def discover_audio_files(
    target: str | Path,
    *,
    recursive: bool = False,
    extensions: frozenset[str] = SUPPORTED_AUDIO_EXTENSIONS,
) -> list[Path]:
    """단일 파일 또는 디렉터리에서 처리 가능한 오디오 파일 목록을 탐색합니다."""
    path = Path(target)
    if not path.exists():
        raise AudioLoadError(f"대상 경로를 찾을 수 없습니다: {path}")

    if path.is_file():
        return [path]

    if not path.is_dir():
        raise AudioLoadError(f"파일 또는 디렉터리가 아닙니다: {path}")

    pattern = "**/*" if recursive else "*"
    files = sorted(
        item
        for item in path.glob(pattern)
        if item.is_file() and item.suffix.lower() in extensions
    )
    if not files:
        raise AudioLoadError(f"디렉터리에서 지원하는 오디오 파일을 찾지 못했습니다: {path}")
    return files


class AudioLoader:
    """독립 사용 가능한 오디오 파일 로더."""

    def __init__(self, target_sample_rate: int = 16000) -> None:
        if target_sample_rate <= 0:
            raise AudioLoadError(f"샘플레이트는 양수여야 합니다: {target_sample_rate}")
        self.target_sample_rate = target_sample_rate

    def _validate_path(self, path: str | Path) -> Path:
        file_path = Path(path)
        if not file_path.exists():
            raise AudioLoadError(f"오디오 파일을 찾을 수 없습니다: {file_path}")
        if not file_path.is_file():
            raise AudioLoadError(f"오디오 경로가 파일이 아닙니다: {file_path}")
        try:
            size = file_path.stat().st_size
        except OSError as exc:
            raise AudioLoadError(f"파일 상태를 확인할 수 없습니다: {file_path}") from exc
        if size == 0:
            raise AudioLoadError(f"빈 오디오 파일입니다(0 바이트): {file_path}")
        return file_path

    def inspect(self, path: str | Path) -> AudioInfo:
        """오디오 파일의 메타데이터(길이, 샘플레이트, 채널, 크기)를 추출합니다."""
        file_path = self._validate_path(path)
        size_bytes = file_path.stat().st_size

        try:
            with av.open(str(file_path)) as container:
                if not container.streams.audio:
                    raise AudioLoadError(f"오디오 스트림이 없는 파일입니다: {file_path}")
                stream = container.streams.audio[0]
                cctx = getattr(stream, "codec_context", None)
                sample_rate = int((cctx.rate if cctx is not None else stream.rate) or self.target_sample_rate)
                channels = int((cctx.channels if cctx is not None else stream.channels) or 1)

                duration: float | None = None
                if stream.duration is not None and stream.time_base is not None:
                    duration = float(stream.duration * stream.time_base)
                elif container.duration is not None:
                    duration = float(container.duration / av.time_base)

                if duration is None or duration <= 0:
                    # 컨테이너 헤더에 길이가 누락된 경우 프레임 수로 직접 계산
                    total_samples = 0
                    for frame in container.decode(stream):
                        total_samples += frame.samples
                    duration = total_samples / float(sample_rate) if sample_rate > 0 else 0.0

                return AudioInfo(
                    path=str(file_path),
                    duration=round(max(duration, 0.0), 3),
                    sample_rate=sample_rate,
                    channels=channels,
                    size_bytes=size_bytes,
                )
        except AudioLoadError:
            raise
        except (av.FFmpegError, OSError, ValueError) as exc:
            raise AudioLoadError(f"오디오 파일을 분석하지 못했습니다({file_path}): {exc}") from exc

    def load_pcm(
        self,
        path: str | Path,
        *,
        sample_rate: int | None = None,
    ) -> tuple[np.ndarray, AudioInfo]:
        """오디오 파일을 지정 샘플레이트의 모노 float32 PCM 배열([-1.0, 1.0])로 디코딩합니다."""
        file_path = self._validate_path(path)
        out_rate = sample_rate or self.target_sample_rate
        if out_rate <= 0:
            raise AudioLoadError(f"샘플레이트는 양수여야 합니다: {out_rate}")

        size_bytes = file_path.stat().st_size
        chunks: list[np.ndarray] = []

        try:
            with av.open(str(file_path)) as container:
                if not container.streams.audio:
                    raise AudioLoadError(f"오디오 스트림이 없는 파일입니다: {file_path}")
                stream = container.streams.audio[0]
                resampler = av.AudioResampler(
                    format="fltp",
                    layout="mono",
                    rate=out_rate,
                )

                for frame in container.decode(stream):
                    resampled_frames = resampler.resample(frame)
                    for resampled in resampled_frames:
                        arr = resampled.to_ndarray()
                        if arr.ndim > 1:
                            arr = arr[0]
                        chunks.append(np.asarray(arr, dtype=np.float32).reshape(-1))

                # 리샘플러 내부 버퍼 플러시
                for flushed in resampler.resample(None):
                    arr = flushed.to_ndarray()
                    if arr.ndim > 1:
                        arr = arr[0]
                    chunks.append(np.asarray(arr, dtype=np.float32).reshape(-1))
        except AudioLoadError:
            raise
        except (av.FFmpegError, OSError, ValueError) as exc:
            raise AudioLoadError(f"오디오 디코딩에 실패했습니다({file_path}): {exc}") from exc

        if not chunks:
            raise AudioLoadError(f"디코딩된 오디오 샘플이 없습니다: {file_path}")

        samples = np.concatenate(chunks, axis=0)
        if samples.size == 0:
            raise AudioLoadError(f"오디오 샘플 길이가 0입니다: {file_path}")

        samples = np.clip(samples, -1.0, 1.0).astype(np.float32, copy=False)
        duration = round(float(samples.size) / float(out_rate), 3)
        info = AudioInfo(
            path=str(file_path),
            duration=duration,
            sample_rate=out_rate,
            channels=1,
            size_bytes=size_bytes,
        )
        return samples, info

    @staticmethod
    def write_wav(
        samples: np.ndarray,
        output_path: str | Path,
        *,
        sample_rate: int = 16000,
    ) -> int:
        """float32 모노 PCM 배열을 16-bit PCM WAV 파일로 저장하고 바이트 크기를 반환합니다."""
        if sample_rate <= 0:
            raise AudioLoadError(f"샘플레이트는 양수여야 합니다: {sample_rate}")
        if samples.size == 0:
            raise AudioLoadError("저장할 오디오 샘플이 비어 있습니다.")

        dest = Path(output_path)
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            clipped = np.clip(np.asarray(samples, dtype=np.float32).reshape(-1), -1.0, 1.0)
            pcm16 = (clipped * 32767.0).astype("<i2")
            with wave.open(str(dest), "wb") as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(sample_rate)
                wav_file.writeframes(pcm16.tobytes())
            return dest.stat().st_size
        except OSError as exc:
            raise AudioLoadError(f"WAV 파일 저장에 실패했습니다({dest}): {exc}") from exc

    def convert_to_wav(
        self,
        source_path: str | Path,
        output_path: str | Path,
        *,
        sample_rate: int | None = None,
    ) -> AudioInfo:
        """임의 오디오/영상 파일을 16-bit 모노 WAV로 변환합니다."""
        out_rate = sample_rate or self.target_sample_rate
        samples, info = self.load_pcm(source_path, sample_rate=out_rate)
        size_bytes = self.write_wav(samples, output_path, sample_rate=out_rate)
        return AudioInfo(
            path=str(output_path),
            duration=info.duration,
            sample_rate=out_rate,
            channels=1,
            size_bytes=size_bytes,
        )
