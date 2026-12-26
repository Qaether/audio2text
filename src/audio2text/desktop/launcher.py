"""Lightweight pywebview desktop wrapper for audio2text (Phase 3).

Runs the local FastAPI web UI in a background thread and opens a native desktop
window with optional always-on-top mini caption overlay mode.
"""

from __future__ import annotations

import argparse
import ctypes
import logging
import os
import re
import socket
import sys
import threading
import time
import webbrowser
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
import uvicorn

from audio2text.exceptions import WebServerError
from audio2text.web.server import create_app

logger = logging.getLogger(__name__)
_INVALID_FILENAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_WINDOWS_APP_USER_MODEL_ID = "Qaether.audio2text.Desktop"


def _resolve_static_assets_dir() -> Path:
    """Resolve static icon assets in both source and PyInstaller frozen bundles."""
    meipass = getattr(sys, "_MEIPASS", None)
    if getattr(sys, "frozen", False) and meipass:
        bundled = Path(meipass) / "audio2text" / "web" / "static"
        if bundled.is_dir():
            return bundled
    return Path(__file__).resolve().parent.parent / "web" / "static"


def resolve_app_icon_path() -> Path | None:
    """Return the platform-appropriate app icon path (.ico on Windows, .png elsewhere)."""
    static_dir = _resolve_static_assets_dir()
    candidates = (
        (static_dir / "icon.ico", static_dir / "icon.png")
        if sys.platform == "win32"
        else (static_dir / "icon.png", static_dir / "icon.ico")
    )
    for path in candidates:
        if path.is_file():
            return path
    return None


def _set_windows_app_user_model_id() -> None:
    """Assign an explicit Windows AppUserModelID so the taskbar uses the app icon instead of pythonw."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(_WINDOWS_APP_USER_MODEL_ID)
    except (AttributeError, OSError) as exc:
        logger.debug("Could not set Windows AppUserModelID: %s", exc)


def sanitize_filename(filename: str, default: str = "meeting_notes.md") -> str:
    """Sanitize a suggested filename for safe cross-platform Save dialogs."""
    cleaned = _INVALID_FILENAME_RE.sub("_", (filename or "").strip()).strip(". ")
    return cleaned or default


class DesktopBridgeAPI:
    """JavaScript-callable native desktop helpers exposed via pywebview js_api."""

    def __init__(self, *, webview_module: Any | None = None) -> None:
        self._window: Any | None = None
        self._webview = webview_module

    def attach_window(self, window: Any) -> None:
        """Bind the active pywebview window instance."""
        self._window = window

    def save_text_file(self, filename: str, content: str) -> dict[str, Any]:
        """Open a native OS Save dialog and write UTF-8 text to the chosen file."""
        safe_name = sanitize_filename(filename)
        if self._window is None:
            return {"saved": False, "error": "Desktop window is not initialized."}

        wv = self._webview
        if wv is None:
            try:
                import webview as wv_mod

                wv = wv_mod
            except ImportError as exc:
                return {"saved": False, "error": f"pywebview is not available: {exc}"}

        file_dialog_enum = getattr(wv, "FileDialog", None)
        save_mode = getattr(file_dialog_enum, "SAVE", getattr(wv, "SAVE_DIALOG", 20))

        ext = Path(safe_name).suffix.lower()
        file_types_map = {
            ".md": ("Markdown Files (*.md)", "Text Files (*.txt)", "All Files (*.*)"),
            ".txt": ("Text Files (*.txt)", "All Files (*.*)"),
            ".srt": ("SubRip Subtitle (*.srt)", "All Files (*.*)"),
            ".vtt": ("WebVTT Subtitle (*.vtt)", "All Files (*.*)"),
            ".json": ("JSON Files (*.json)", "All Files (*.*)"),
        }
        file_types = file_types_map.get(ext, ("All Files (*.*)",))

        try:
            selection = self._window.create_file_dialog(
                save_mode,
                save_filename=safe_name,
                file_types=file_types,
            )
        except Exception as exc:
            logger.warning("Native Save dialog failed: %s", exc)
            return {"saved": False, "error": f"Failed to open save dialog: {exc}"}

        if not selection:
            return {"saved": False, "cancelled": True}

        target_raw = selection[0] if isinstance(selection, (list, tuple)) else selection
        if not target_raw:
            return {"saved": False, "cancelled": True}

        dest = Path(str(target_raw))
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(str(content), encoding="utf-8")
            return {"saved": True, "path": str(dest)}
        except OSError as exc:
            logger.warning("Failed to write saved file (%s): %s", dest, exc)
            return {"saved": False, "error": f"Failed to write file: {exc}"}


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

        _set_windows_app_user_model_id()
        icon_path = resolve_app_icon_path()
        bridge = DesktopBridgeAPI(webview_module=webview)
        window = webview.create_window(
            title="audio2text — Live Meeting Translation",
            url=target_url,
            width=width,
            height=height,
            on_top=bool(args.always_on_top),
            js_api=bridge,
        )
        bridge.attach_window(window)
        webview.start(icon=str(icon_path) if icon_path is not None else None)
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
