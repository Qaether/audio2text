"""audio2text 터미널 CLI 엔트리포인트 모듈."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from audio2text.config import TranscribeConfig
from audio2text.exceptions import Audio2TextError
from audio2text.formatters.export import SUPPORTED_FORMATS, export_transcript, format_transcript
from audio2text.pipeline import Transcriber


def build_parser() -> argparse.ArgumentParser:
    """CLI 인자 파서를 생성합니다."""
    parser = argparse.ArgumentParser(
        prog="audio2text",
        description="하이브리드(로컬 faster-whisper + OpenAI) 오디오 원문 추출 도구",
    )
    parser.add_argument(
        "target",
        help="변환할 오디오 파일 또는 오디오 폴더 경로",
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "local", "openai"),
        default=None,
        help="STT 실행 모드 (기본값: 환경변수 또는 auto)",
    )
    parser.add_argument(
        "--prefer",
        choices=("openai", "local"),
        default=None,
        help="auto 모드에서 우선 시도할 엔진",
    )
    parser.add_argument(
        "--lang",
        default=None,
        help="입력 언어 ISO 639-1 코드(en, ja, zh, ko 등) 또는 auto",
    )
    parser.add_argument(
        "--local-model",
        default=None,
        help="로컬 faster-whisper 모델명 (예: tiny, base, small, medium, large-v3-turbo)",
    )
    parser.add_argument(
        "--openai-model",
        default=None,
        help="OpenAI STT 모델명 (기본: gpt-transcribe)",
    )
    parser.add_argument(
        "--format",
        default="txt",
        help=f"출력 포맷(쉼표 구분 가능: {', '.join(sorted(SUPPORTED_FORMATS))})",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="결과 파일을 저장할 디렉터리 경로 (미지정 시 표준 출력)",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="디렉터리 지정 시 하위 폴더까지 재귀 탐색",
    )
    parser.add_argument(
        "--env-dir",
        default=None,
        help=".env / .env.local을 불러올 디렉터리 경로",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI 메인 실행 함수."""
    parser = build_parser()
    args = parser.parse_args(argv)

    formats = [item.strip().lower() for item in args.format.split(",") if item.strip()]
    if not formats:
        print("[오류] 최소 1개 이상의 출력 포맷을 지정하세요.", file=sys.stderr)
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
            on_fallback=lambda reason, _: print(f"[안내] 폴백 전환: {reason}", file=sys.stderr),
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
                    f"[{idx}/{total}] 처리 중: {p.name}",
                    file=sys.stderr,
                ),
            )
            print(
                f"완료: {len(results)}개 파일 변환 결과를 '{output_dir}'에 저장했습니다.",
                file=sys.stderr,
            )
            return 0

        result = transcriber.transcribe(target_path)
        if args.output:
            saved = export_transcript(
                result,
                output_dir=args.output,
                stem=target_path.stem,
                formats=formats,
            )
            for saved_path in saved:
                print(f"저장 완료: {saved_path}", file=sys.stderr)
        else:
            for fmt in formats:
                print(format_transcript(result, fmt), end="")
        return 0
    except Audio2TextError as exc:
        print(f"[오류] {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n[중단] 사용자에 의해 작업이 취소되었습니다.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
