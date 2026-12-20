"""로컬 웹 UI 서버 실행 CLI (`audio2text-web`)."""

from __future__ import annotations

import argparse
import os
import sys
import webbrowser
from collections.abc import Sequence

import uvicorn

from audio2text.config import load_env_values
from audio2text.web.server import create_app


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="audio2text-web",
        description="audio2text 로컬 웹 UI 서버를 실행합니다.",
    )
    parser.add_argument("--host", default=None, help="바인딩 호스트 (기본: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=None, help="포트 번호 (기본: 8765)")
    parser.add_argument("--open", action="store_true", help="실행 시 기본 브라우저 자동 열기")
    parser.add_argument("--env-dir", default=None, help=".env / .env.local 디렉터리 경로")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")

    parser = build_parser()
    args = parser.parse_args(argv)
    env = load_env_values(args.env_dir)

    host = args.host or env.get("AUDIO2TEXT_WEB_HOST", "").strip() or "127.0.0.1"
    port_raw = args.port or int(env.get("AUDIO2TEXT_WEB_PORT", "8765") or 8765)
    url = f"http://{host}:{port_raw}"

    app = create_app(env_dir=args.env_dir)
    if args.open:
        webbrowser.open(url)

    print(f"audio2text 로컬 웹 UI 실행 중: {url}", file=sys.stderr)
    uvicorn.run(app, host=host, port=port_raw, log_level="info", log_config=None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
