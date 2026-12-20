"""합성 WAV 오디오를 이용한 AudioLoader 및 AudioChunker 단위 테스트."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from audio2text.audio.chunker import AudioChunker
from audio2text.audio.loader import AudioLoader, discover_audio_files
from audio2text.exceptions import AudioChunkError, AudioLoadError


def _create_sine_wav(path: Path, *, duration_sec: float = 2.0, sample_rate: int = 16000) -> Path:
    t = np.linspace(0.0, duration_sec, int(sample_rate * duration_sec), endpoint=False)
    wave_data = (0.3 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    AudioLoader.write_wav(wave_data, path, sample_rate=sample_rate)
    return path


def test_audio_loader_inspect_load_and_convert(tmp_path: Path) -> None:
    src = _create_sine_wav(tmp_path / "tone.wav", duration_sec=2.0, sample_rate=22050)
    loader = AudioLoader(target_sample_rate=16000)

    info = loader.inspect(src)
    assert info.sample_rate == 22050
    assert info.channels == 1
    assert abs(info.duration - 2.0) < 0.05
    assert info.size_bytes > 0

    samples, pcm_info = loader.load_pcm(src)
    assert samples.dtype == np.float32
    assert pcm_info.sample_rate == 16000
    assert abs(pcm_info.duration - 2.0) < 0.05

    converted_path = tmp_path / "out" / "normalized.wav"
    out_info = loader.convert_to_wav(src, converted_path)
    assert converted_path.is_file()
    assert out_info.sample_rate == 16000


def test_audio_loader_error_handling(tmp_path: Path) -> None:
    loader = AudioLoader()

    with pytest.raises(AudioLoadError):
        loader.inspect(tmp_path / "missing.wav")

    empty = tmp_path / "empty.wav"
    empty.write_bytes(b"")
    with pytest.raises(AudioLoadError):
        loader.inspect(empty)

    corrupted = tmp_path / "bad.wav"
    corrupted.write_bytes(b"not a valid audio container")
    with pytest.raises(AudioLoadError):
        loader.load_pcm(corrupted)


def test_audio_chunker_splits_with_quiet_boundary(tmp_path: Path) -> None:
    sr = 16000
    # 2.5초 톤 + 0.5초 무음 + 2.5초 톤 = 총 5.5초 오디오
    tone1 = (0.4 * np.sin(2 * np.pi * 440.0 * np.linspace(0, 2.5, int(sr * 2.5)))).astype(np.float32)
    silence = np.zeros(int(sr * 0.5), dtype=np.float32)
    tone2 = (0.4 * np.sin(2 * np.pi * 660.0 * np.linspace(0, 2.5, int(sr * 2.5)))).astype(np.float32)
    wav_path = tmp_path / "long.wav"
    AudioLoader.write_wav(np.concatenate([tone1, silence, tone2]), wav_path, sample_rate=sr)

    chunker = AudioChunker(
        chunk_duration_seconds=3.0,
        max_chunk_bytes=24 * 1024 * 1024,
        sample_rate=sr,
        silence_search_window_seconds=1.0,
    )
    info = AudioLoader().inspect(wav_path)
    assert chunker.needs_chunking(info)

    with chunker.split_temp(wav_path) as chunks:
        assert len(chunks) >= 2
        assert chunks[0].start_offset == 0.0
        # 분할 경계가 무음 구간(2.5~3.0초) 근처에 위치해야 함
        assert 2.4 <= chunks[0].end_offset <= 3.05
        assert chunks[1].start_offset == chunks[0].end_offset
        assert abs(chunks[-1].end_offset - 5.5) < 0.05
        for chunk in chunks:
            assert Path(chunk.audio_path).is_file()


def test_audio_chunker_invalid_params_and_discover(tmp_path: Path) -> None:
    with pytest.raises(AudioChunkError):
        AudioChunker(chunk_duration_seconds=0)
    with pytest.raises(AudioLoadError):
        discover_audio_files(tmp_path / "no_such_dir")
    with pytest.raises(AudioLoadError):
        discover_audio_files(tmp_path)  # 빈 디렉터리

    _create_sine_wav(tmp_path / "a.wav", duration_sec=0.5)
    found = discover_audio_files(tmp_path)
    assert len(found) == 1 and found[0].name == "a.wav"
