"""Phase 1 CLI 및 Transcriber 파사드 단위 테스트."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from audio2text import cli
from audio2text.audio.loader import AudioLoader
from audio2text.models import TranscriptResult, TranscriptSegment


def _make_wav(path: Path) -> Path:
    samples = np.zeros(8000, dtype=np.float32)
    AudioLoader.write_wav(samples, path, sample_rate=16000)
    return path


def test_cli_single_file_and_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    wav_file = _make_wav(tmp_path / "sample.wav")

    class _FakeTranscriber:
        def __init__(self, config: object, **kwargs: object) -> None:
            self.config = config

        def transcribe(self, audio_path: str | Path, **kwargs: object) -> TranscriptResult:
            return TranscriptResult(
                text="안녕하세요 회의입니다.",
                segments=[
                    TranscriptSegment(start=0.0, end=1.0, text="안녕하세요 회의입니다.", language="ko")
                ],
                language="ko",
                duration=1.0,
                provider="local:faster-whisper",
                model="tiny",
                source_path=str(audio_path),
            )

        def transcribe_batch(
            self,
            target: str | Path,
            *,
            output_dir: str | Path | None = None,
            formats: tuple[str, ...] | list[str] = ("txt",),
            **kwargs: object,
        ) -> list[TranscriptResult]:
            res = self.transcribe(wav_file)
            if output_dir is not None:
                from audio2text.formatters.export import export_transcript

                export_transcript(res, output_dir, stem="sample", formats=formats)
            return [res]

    monkeypatch.setattr(cli, "Transcriber", _FakeTranscriber)

    # 표준 출력 확인
    exit_code = cli.main([str(wav_file), "--mode", "local", "--format", "txt"])
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "안녕하세요 회의입니다." in captured.out

    # 파일 저장 확인 (다중 포맷)
    out_dir = tmp_path / "out"
    exit_code = cli.main([str(wav_file), "--mode", "local", "--format", "txt,srt,json", "--output", str(out_dir)])
    assert exit_code == 0
    assert (out_dir / "sample.txt").is_file()
    assert (out_dir / "sample.srt").is_file()
    assert (out_dir / "sample.json").is_file()

    # 디렉터리 일괄 처리 확인
    batch_out = tmp_path / "batch_out"
    exit_code = cli.main([str(tmp_path), "--mode", "local", "--format", "vtt", "--output", str(batch_out)])
    assert exit_code == 0
    assert (batch_out / "sample.vtt").is_file()


def test_cli_returns_error_code_on_missing_file(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = cli.main([str(tmp_path / "nonexistent.wav"), "--mode", "local"])
    assert exit_code == 1
    assert "[Error]" in capsys.readouterr().err
