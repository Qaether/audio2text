"""TXT, SRT, VTT, JSON 포매터 및 파일 내보내기 단위 테스트."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from audio2text.exceptions import ExportError
from audio2text.formatters.export import (
    export_transcript,
    format_json,
    format_srt,
    format_transcript,
    format_txt,
    format_vtt,
)
from audio2text.models import TranscriptResult, TranscriptSegment


def _sample_result() -> TranscriptResult:
    return TranscriptResult(
        text="Hello everyone. Let's begin.",
        segments=[
            TranscriptSegment(start=0.0, end=1.5, text="Hello everyone.", language="en", speaker="me"),
            TranscriptSegment(start=65.25, end=68.0, text="Let's begin.", language="en"),
        ],
        language="en",
        duration=68.0,
        provider="local:faster-whisper",
        model="small",
        source_path="meeting_01.wav",
    )


def test_format_txt_srt_vtt_json() -> None:
    result = _sample_result()

    txt = format_txt(result)
    assert "[me] Hello everyone." in txt
    assert "Let's begin." in txt

    srt = format_srt(result)
    assert "1\n00:00:00,000 --> 00:00:01,500\n[me] Hello everyone." in srt
    assert "2\n00:01:05,250 --> 00:01:08,000\nLet's begin." in srt

    vtt = format_vtt(result)
    assert vtt.startswith("WEBVTT")
    assert "00:00:00.000 --> 00:00:01.500\n<v me>Hello everyone." in vtt
    assert "00:01:05.250 --> 00:01:08.000\nLet's begin." in vtt

    parsed = json.loads(format_json(result))
    assert parsed["language"] == "en"
    assert len(parsed["segments"]) == 2
    assert parsed["segments"][0]["speaker"] == "me"


def test_export_transcript_writes_multiple_formats(tmp_path: Path) -> None:
    result = _sample_result()
    paths = export_transcript(result, tmp_path, formats=("txt", "srt", "vtt", "json"))
    assert len(paths) == 4
    assert {p.suffix for p in paths} == {".txt", ".srt", ".vtt", ".json"}
    for path in paths:
        assert path.exists()
        assert path.read_text(encoding="utf-8").strip()


def test_format_and_export_error_handling(tmp_path: Path) -> None:
    result = _sample_result()
    with pytest.raises(ExportError):
        format_transcript(result, "docx")
    with pytest.raises(ExportError):
        export_transcript(result, tmp_path, formats=())
