# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for building the standalone audio2text Windows desktop app."""

from __future__ import annotations

import os
from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_submodules

REPO_ROOT = Path(SPECPATH).resolve()
SRC_DIR = REPO_ROOT / "src"
STATIC_DIR = SRC_DIR / "audio2text" / "web" / "static"
ICON_PATH = STATIC_DIR / "icon.ico"
ONEFILE = os.environ.get("AUDIO2TEXT_ONEFILE", "0").strip() == "1"

datas = [
    (str(STATIC_DIR), "audio2text/web/static"),
]
binaries = []
hiddenimports = [
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.http.h11_impl",
    "uvicorn.protocols.http.httptools_impl",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.protocols.websockets.websockets_impl",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    "multipart",
    "python_multipart",
    "certifi",
]

for pkg in ("webview", "pythonnet", "clr_loader", "av", "sounddevice", "_sounddevice_data", "pyaudiowpatch"):
    try:
        pkg_datas, pkg_bins, pkg_hidden = collect_all(pkg)
        datas += pkg_datas
        binaries += pkg_bins
        hiddenimports += pkg_hidden
    except Exception:
        pass

for subpkg in ("websockets", "audio2text"):
    try:
        hiddenimports += collect_submodules(subpkg)
    except Exception:
        pass

excludes = [
    "torch",
    "torchaudio",
    "torchvision",
    "pyannote",
    "matplotlib",
    "scipy",
    "tkinter",
    "pytest",
    "IPython",
    "jupyter",
]

a = Analysis(
    [str(REPO_ROOT / "scripts" / "pyinstaller_entry.py")],
    pathex=[str(SRC_DIR)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

if ONEFILE:
    exe = EXE(
        pyz,
        a.scripts,
        a.binaries,
        a.datas,
        [],
        name="audio2text",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        runtime_tmpdir=None,
        console=False,
        disable_windowed_traceback=False,
        icon=str(ICON_PATH) if ICON_PATH.is_file() else None,
    )
else:
    exe = EXE(
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        name="audio2text",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=False,
        disable_windowed_traceback=False,
        icon=str(ICON_PATH) if ICON_PATH.is_file() else None,
    )
    coll = COLLECT(
        exe,
        a.binaries,
        a.datas,
        strip=False,
        upx=False,
        upx_exclude=[],
        name="audio2text",
    )
