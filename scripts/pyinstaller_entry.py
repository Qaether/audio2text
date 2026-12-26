"""PyInstaller entry point for the audio2text desktop executable."""

from __future__ import annotations

import multiprocessing
import sys

from audio2text.desktop.launcher import main

if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
