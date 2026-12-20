"""STT 결과를 TXT, SRT, VTT, JSON 포맷으로 직렬화 및 저장하는 독립 모듈."""

from __future__ import annotations

import json
from pathlib import Path

from audio2text.exceptions import ExportError
from audio2text.models import TranscriptResult

SUPPORTED_FORMATS: frozenset[str] = frozenset({"txt", "srt", "vtt", "json"})


def _format_timestamp(seconds: float, *, decimal_separator: str) -> str:
    """초 단위 시각을 HH:MM:SS{sep}mmm 형식으로 변환합니다."""
    total_ms = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1_000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{decimal_separator}{millis:03d}"


def format_txt(result: TranscriptResult, *, include_speakers: bool = True) -> str:
    """순수 텍스트 포맷으로 변환합니다."""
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
    """SRT 자막 포맷으로 변환합니다."""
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
    """WebVTT 자막 포맷으로 변환합니다."""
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
    """JSON 포맷으로 변환합니다."""
    try:
        return json.dumps(result.to_dict(), ensure_ascii=False, indent=indent) + "\n"
    except (TypeError, ValueError) as exc:
        raise ExportError(f"JSON 직렬화에 실패했습니다: {exc}") from exc


def format_transcript(result: TranscriptResult, fmt: str) -> str:
    """지정한 포맷 문자열('txt'|'srt'|'vtt'|'json')으로 변환합니다."""
    normalized = fmt.strip().lower()
    if normalized not in SUPPORTED_FORMATS:
        raise ExportError(
            f"지원하지 않는 출력 포맷입니다: '{fmt}'. 허용 포맷: {sorted(SUPPORTED_FORMATS)}"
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
    """변환 결과를 하나 이상의 포맷 파일로 저장하고 생성된 경로 목록을 반환합니다."""
    if not formats:
        raise ExportError("저장할 출력 포맷을 최소 1개 이상 지정해야 합니다.")

    base_name = stem
    if not base_name:
        base_name = Path(result.source_path).stem if result.source_path else "transcript"
    if not base_name.strip():
        raise ExportError("출력 파일 이름(stem)은 비어 있을 수 없습니다.")

    dest_dir = Path(output_dir)
    try:
        dest_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ExportError(f"출력 디렉터리를 생성하지 못했습니다({dest_dir}): {exc}") from exc

    written_paths: list[Path] = []
    for raw_fmt in formats:
        fmt = raw_fmt.strip().lower()
        content = format_transcript(result, fmt)
        file_path = dest_dir / f"{base_name}.{fmt}"
        try:
            file_path.write_text(content, encoding="utf-8")
        except OSError as exc:
            raise ExportError(f"결과 파일 저장에 실패했습니다({file_path}): {exc}") from exc
        written_paths.append(file_path)
    return written_paths
