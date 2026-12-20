"""독립 데스크톱 래퍼 모듈 (Phase 3)."""

from audio2text.desktop.launcher import EmbeddedWebServer, find_free_port

__all__ = [
    "EmbeddedWebServer",
    "find_free_port",
]
