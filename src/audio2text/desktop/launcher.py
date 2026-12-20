"""Lightweight pywebview desktop wrapper for audio2text (Phase 3).

Runs the local FastAPI web UI in a background thread and opens a native desktop
window with optional always-on-top mini caption overlay mode.
"""

from __future__ import annotations

import argparse
import logging
import os
import socket
import sys
import threading
import time
import webbrowser
from collections.abc import Sequence

import httpx
import uvicorn

from audio2text.exceptions import WebServerError
from audio2text.web.server import create_app

logger = logging.getLogger(__name__)


def _ensure_stdio_streams() -> None:
    """Prevent logging crashes under Windows pythonw.exe where stdout/stderr can be None."""
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")


def find_free_port(host: str = "127.0.0.1") -> int:
    """Find an available local TCP port."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind((host, 0))
            return int(sock.getsockname()[1])
    except OSError as exc:
        raise WebServerError(f"Failed to allocate a free local port on {host}: {exc}") from exc


class EmbeddedWebServer:
    """Runs the FastAPI web app inside a background uvicorn thread."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int | None = None,
        env_dir: str | None = None,
    ) -> None:
        self.host = host
        self.port = port or find_free_port(host)
        self._app = create_app(env_dir=env_dir)
        self._server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self, *, ready_timeout: float = 10.0) -> str:
        """Start the background server and wait until /api/health returns 200 OK."""
        config = uvicorn.Config(
            self._app,
            host=self.host,
            port=self.port,
            log_level="warning",
            log_config=None,
        )
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, daemon=True)
        self._thread.start()

        deadline = time.monotonic() + ready_timeout
        health_url = f"{self.url}/api/health"
        while time.monotonic() < deadline:
            try:
                resp = httpx.get(health_url, timeout=0.5)
                if resp.status_code == 200:
                    return self.url
            except httpx.HTTPError as exc:
                logger.debug("Waiting for embedded web server (%s): %s", health_url, exc)
            time.sleep(0.1)

        self.stop()
        raise WebServerError(f"Local web server did not become ready within {ready_timeout}s: {self.url}")

    def stop(self) -> None:
        """Shut down the embedded background server cleanly."""
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._server = None
        self._thread = None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="audio2text-app",
        description="Launch the audio2text desktop app (supports always-on-top mini caption mode).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Local server host")
    parser.add_argument("--port", type=int, default=None, help="Bind port (auto-assigned if omitted)")
    parser.add_argument(
        "--always-on-top",
        action="store_true",
        help="Keep the app window pinned above other windows",
    )
    parser.add_argument(
        "--overlay",
        action="store_true",
        help="Start in compact live-caption overlay mode",
    )
    parser.add_argument(
        "--browser-fallback",
        action="store_true",
        help="Fall back to the default browser if pywebview is unavailable",
    )
    parser.add_argument("--env-dir", default=None, help="Directory containing .env / .env.local")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    _ensure_stdio_streams()
    parser = build_parser()
    args = parser.parse_args(argv)

    server = EmbeddedWebServer(host=args.host, port=args.port, env_dir=args.env_dir)
    try:
        base_url = server.start()
        target_url = f"{base_url}/?mode=overlay" if args.overlay else base_url
        width, height = (860, 280) if args.overlay else (1200, 820)

        try:
            import webview
        except ImportError as exc:
            if args.browser_fallback:
                webbrowser.open(target_url)
                print(f"pywebview not installed; opened in browser: {target_url}", file=sys.stderr)
                if sys.stdin is not None and hasattr(sys.stdin, "isatty") and sys.stdin.isatty():
                    input("Press Enter to exit...")
                else:
                    # Headless (pythonw) mode has no interactive stdin; keep server alive until terminated
                    threading.Event().wait()
                return 0
            raise WebServerError(
                "'pywebview' is required for desktop mode. Install with "
                "`uv sync --extra desktop` or pass --browser-fallback."
            ) from exc

        webview.create_window(
            title="audio2text — Live Meeting Translation",
            url=target_url,
            width=width,
            height=height,
            on_top=bool(args.always_on_top),
        )
        webview.start()
        return 0
    except WebServerError as exc:
        print(f"[Error] {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    finally:
        server.stop()


if __name__ == "__main__":
    raise SystemExit(main())
