"""Standalone output formatters (TXT, SRT, VTT, JSON) for STT results."""

from __future__ import annotations

import json
from pathlib import Path

from audio2text.exceptions import ExportError
from audio2text.models import TranscriptResult

SUPPORTED_FORMATS: frozenset[str] = frozenset({"txt", "srt", "vtt", "json"})


def _format_timestamp(seconds: float, *, decimal_separator: str) -> str:
    """Format seconds as HH:MM:SS{sep}mmm."""
    total_ms = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1_000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{decimal_separator}{millis:03d}"


def format_txt(result: TranscriptResult, *, include_speakers: bool = True) -> str:
    """Format transcript as plain text."""
    if result.segments:
        lines: list[str] = []
        for seg in result.segments:
            if not seg.text:
                continue
            if include_speakers and seg.speaker:
                lines.append(f"[{seg.speaker}] {seg.text}")
            else:
                lines.append(seg.text)
        if lines:
            return "\n".join(lines) + "\n"
    return (result.text + "\n") if result.text else ""


def format_srt(result: TranscriptResult, *, include_speakers: bool = True) -> str:
    """Format transcript as SRT subtitles."""
    blocks: list[str] = []
    segments = result.segments
    if not segments and result.text:
        start = _format_timestamp(0.0, decimal_separator=",")
        end = _format_timestamp(max(result.duration, 1.0), decimal_separator=",")
        return f"1\n{start} --> {end}\n{result.text}\n"

    idx = 1
    for seg in segments:
        if not seg.text:
            continue
        start = _format_timestamp(seg.start, decimal_separator=",")
        end = _format_timestamp(seg.end, decimal_separator=",")
        prefix = f"[{seg.speaker}] " if (include_speakers and seg.speaker) else ""
        blocks.append(f"{idx}\n{start} --> {end}\n{prefix}{seg.text}")
        idx += 1
    return ("\n\n".join(blocks) + "\n") if blocks else ""


def format_vtt(result: TranscriptResult, *, include_speakers: bool = True) -> str:
    """Format transcript as WebVTT subtitles."""
    lines = ["WEBVTT", ""]
    segments = result.segments
    if not segments and result.text:
        start = _format_timestamp(0.0, decimal_separator=".")
        end = _format_timestamp(max(result.duration, 1.0), decimal_separator=".")
        lines.append(f"{start} --> {end}")
        lines.append(result.text)
        lines.append("")
        return "\n".join(lines)

    for seg in segments:
        if not seg.text:
            continue
        start = _format_timestamp(seg.start, decimal_separator=".")
        end = _format_timestamp(seg.end, decimal_separator=".")
        prefix = f"<v {seg.speaker}>" if (include_speakers and seg.speaker) else ""
        lines.append(f"{start} --> {end}")
        lines.append(f"{prefix}{seg.text}")
        lines.append("")
    return "\n".join(lines)


def format_json(result: TranscriptResult, *, indent: int = 2) -> str:
    """Format transcript as JSON."""
    try:
        return json.dumps(result.to_dict(), ensure_ascii=False, indent=indent) + "\n"
    except (TypeError, ValueError) as exc:
        raise ExportError(f"Failed to serialize transcript to JSON: {exc}") from exc


def format_transcript(result: TranscriptResult, fmt: str) -> str:
    """Render transcript in the requested format ('txt' | 'srt' | 'vtt' | 'json')."""
    normalized = fmt.strip().lower()
    if normalized not in SUPPORTED_FORMATS:
        raise ExportError(
            f"Unsupported output format: '{fmt}'. Allowed: {sorted(SUPPORTED_FORMATS)}"
        )
    if normalized == "txt":
        return format_txt(result)
    if normalized == "srt":
        return format_srt(result)
    if normalized == "vtt":
        return format_vtt(result)
    return format_json(result)


def export_transcript(
    result: TranscriptResult,
    output_dir: str | Path,
    *,
    stem: str | None = None,
    formats: tuple[str, ...] | list[str] = ("txt",),
) -> list[Path]:
    """Save formatted transcript outputs to disk and return written file paths."""
    if not formats:
        raise ExportError("At least one output format must be specified.")

    base_name = stem
    if not base_name:
        base_name = Path(result.source_path).stem if result.source_path else "transcript"
    if not base_name.strip():
        raise ExportError("Output filename stem cannot be empty.")

    dest_dir = Path(output_dir)
    try:
        dest_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ExportError(f"Failed to create output directory ({dest_dir}): {exc}") from exc

    written_paths: list[Path] = []
    for raw_fmt in formats:
        fmt = raw_fmt.strip().lower()
        content = format_transcript(result, fmt)
        file_path = dest_dir / f"{base_name}.{fmt}"
        try:
            file_path.write_text(content, encoding="utf-8")
        except OSError as exc:
            raise ExportError(f"Failed to write output file ({file_path}): {exc}") from exc
        written_paths.append(file_path)
    return written_paths
