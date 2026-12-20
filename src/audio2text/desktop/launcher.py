"""pywebview 기반 경량 데스크톱 래퍼 모듈 (Phase 3).

로컬 FastAPI 웹 UI 서버를 백그라운드 스레드로 띄우고, 네이티브 데스크톱 창
(및 '항상 위(Always-on-top)' 자막 미니 창)으로 실행합니다.
"""

from __future__ import annotations

import argparse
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


def _ensure_stdio_streams() -> None:
    """Windows pythonw.exe 실행 시 sys.stdout/sys.stderr가 None인 환경에서 로깅 크래시를 방지합니다."""
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")


def find_free_port(host: str = "127.0.0.1") -> int:
    """사용 가능한 로컬 TCP 포트를 탐색합니다."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind((host, 0))
            return int(sock.getsockname()[1])
    except OSError as exc:
        raise WebServerError(f"사용 가능한 로컬 포트를 할당하지 못했습니다({host}): {exc}") from exc


class EmbeddedWebServer:
    """FastAPI 앱을 백그라운드 스레드에서 실행·종료하는 임베디드 서버."""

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
        """백그라운드 서버를 시작하고 /api/health 응답이 준비될 때까지 대기합니다."""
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
            except Exception:
                pass
            time.sleep(0.1)

        self.stop()
        raise WebServerError(f"로컬 웹 서버가 {ready_timeout}초 내에 준비되지 않았습니다: {self.url}")

    def stop(self) -> None:
        """백그라운드 서버를 안전하게 종료합니다."""
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._server = None
        self._thread = None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="audio2text-app",
        description="audio2text 데스크톱 앱('항상 위' 자막 창 지원)을 실행합니다.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="로컬 서버 호스트")
    parser.add_argument("--port", type=int, default=None, help="포트 번호 (미지정 시 자동 할당)")
    parser.add_argument(
        "--always-on-top",
        action="store_true",
        help="회의 중 다른 창 위에 항상 고정 표시",
    )
    parser.add_argument(
        "--overlay",
        action="store_true",
        help="실시간 자막 전용 미니 창 모드로 시작",
    )
    parser.add_argument(
        "--browser-fallback",
        action="store_true",
        help="pywebview 사용 불가 시 기본 브라우저로 대체 실행",
    )
    parser.add_argument("--env-dir", default=None, help=".env / .env.local 디렉터리 경로")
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
                print(f"pywebview 미설치로 브라우저에서 열었습니다: {target_url}", file=sys.stderr)
                input("종료하려면 Enter를 누르세요...")
                return 0
            raise WebServerError(
                "데스크톱 창 실행을 위해 'pywebview'가 필요합니다. "
                "`uv sync --extra desktop`으로 설치하거나 --browser-fallback 옵션을 사용하세요."
            ) from exc

        webview.create_window(
            title="audio2text — 실시간 회의 번역",
            url=target_url,
            width=width,
            height=height,
            on_top=bool(args.always_on_top),
        )
        webview.start()
        return 0
    except WebServerError as exc:
        print(f"[오류] {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    finally:
        server.stop()


if __name__ == "__main__":
    raise SystemExit(main())
