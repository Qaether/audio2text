"""Command-line interface entrypoint for audio2text."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from audio2text.config import TranscribeConfig
from audio2text.diarization import create_diarizer
from audio2text.exceptions import Audio2TextError
from audio2text.formatters.export import SUPPORTED_FORMATS, export_transcript, format_transcript
from audio2text.pipeline import Transcriber


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="audio2text",
        description="Hybrid (local faster-whisper + OpenAI) audio-to-text transcription CLI",
    )
    parser.add_argument(
        "target",
        help="Path to an audio/video file or a directory of audio files",
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "local", "openai"),
        default=None,
        help="STT execution mode (default: environment setting or auto)",
    )
    parser.add_argument(
        "--prefer",
        choices=("openai", "local"),
        default=None,
        help="Preferred provider in auto hybrid mode",
    )
    parser.add_argument(
        "--lang",
        default=None,
        help="Input language ISO 639-1 code (en, ko, zh, ja, fr, es, de, etc.) or auto",
    )
    parser.add_argument(
        "--local-model",
        default=None,
        help="Local faster-whisper model name (e.g., tiny, base, small, medium, large-v3-turbo)",
    )
    parser.add_argument(
        "--openai-model",
        default=None,
        help="OpenAI STT model name (default: gpt-transcribe)",
    )
    parser.add_argument(
        "--format",
        default="txt",
        help=f"Output formats, comma-separated ({', '.join(sorted(SUPPORTED_FORMATS))})",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Directory to write exported files (prints to stdout when omitted)",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Search subdirectories recursively when target is a folder",
    )
    parser.add_argument(
        "--diarize",
        action="store_true",
        help="Identify multiple speakers and populate segment speaker labels",
    )
    parser.add_argument(
        "--num-speakers",
        type=int,
        default=None,
        help="Exact number of speakers for diarization (auto-detected if omitted)",
    )
    parser.add_argument(
        "--diarize-mode",
        choices=("auto", "acoustic", "pyannote"),
        default="auto",
        help="Diarization backend: auto (pyannote -> acoustic fallback), acoustic, or pyannote",
    )
    parser.add_argument(
        "--env-dir",
        default=None,
        help="Directory containing .env / .env.local files",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the audio2text CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    formats = [item.strip().lower() for item in args.format.split(",") if item.strip()]
    if not formats:
        print("[Error] Specify at least one output format.", file=sys.stderr)
        return 2

    try:
        config = TranscribeConfig.from_env(
            env_dir=args.env_dir,
            mode=args.mode,
            prefer=args.prefer,
            language=args.lang,
            local_model=args.local_model,
            openai_model=args.openai_model,
        )
        transcriber = Transcriber(
            config,
            on_fallback=lambda reason, _: print(f"[Notice] Fallback triggered: {reason}", file=sys.stderr),
        )

        target_path = Path(args.target)
        if target_path.is_dir():
            output_dir = Path(args.output) if args.output else target_path / "transcripts"
            results = transcriber.transcribe_batch(
                target_path,
                recursive=args.recursive,
                output_dir=output_dir,
                formats=formats,
                on_progress=lambda p, idx, total: print(
                    f"[{idx}/{total}] Processing: {p.name}",
                    file=sys.stderr,
                ),
            )
            print(
                f"Done: Saved transcripts for {len(results)} file(s) to '{output_dir}'.",
                file=sys.stderr,
            )
            return 0

        result = transcriber.transcribe(target_path)
        if args.diarize:
            diarizer = create_diarizer(
                mode=args.diarize_mode,
                env_dir=args.env_dir,
                on_fallback=lambda reason, _: print(f"[Notice] Diarization fallback: {reason}", file=sys.stderr),
            )
            result, dia_info = diarizer.diarize_transcript(
                target_path,
                result,
                num_speakers=args.num_speakers,
            )
            print(
                f"Diarization: {dia_info.num_speakers} speaker(s) via {dia_info.provider}",
                file=sys.stderr,
            )
        if args.output:
            saved = export_transcript(
                result,
                output_dir=args.output,
                stem=target_path.stem,
                formats=formats,
            )
            for saved_path in saved:
                print(f"Saved: {saved_path}", file=sys.stderr)
        else:
            for fmt in formats:
                print(format_transcript(result, fmt), end="")
        return 0
    except Audio2TextError as exc:
        print(f"[Error] {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n[Interrupted] Operation cancelled by user.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
