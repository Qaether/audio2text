"""CLI entrypoint for the local web UI server (`audio2text-web`)."""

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
        description="Start the local audio2text web UI server.",
    )
    parser.add_argument("--host", default=None, help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=None, help="Bind port (default: 8765)")
    parser.add_argument("--open", action="store_true", help="Open default browser on startup")
    parser.add_argument("--env-dir", default=None, help="Directory containing .env / .env.local")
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

    print(f"audio2text local web UI running at: {url}", file=sys.stderr)
    uvicorn.run(app, host=host, port=port_raw, log_level="info", log_config=None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
