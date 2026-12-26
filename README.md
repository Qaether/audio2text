<p align="center">
  <img src="src/audio2text/web/static/icon.png" alt="audio2text icon" width="84" />
</p>

<h1 align="center">audio2text</h1>

<p align="center">
  <strong>Lightweight (~98 MB) BYOK real-time meeting translator, speech-to-text, and Markdown notes desktop app — no GPU, no subscription, no virtual audio cable on Windows.</strong>
</p>

<p align="center">
  <a href="https://github.com/Qaether/audio2text/releases/tag/v0.1.0"><img src="https://img.shields.io/github/v/release/Qaether/audio2text?style=flat-square&color=4f8cff" alt="Release" /></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/license-MIT-30a46c?style=flat-square" alt="MIT License" /></a>
  <img src="https://img.shields.io/badge/python-3.12-3776ab?style=flat-square" alt="Python 3.12" />
  <img src="https://img.shields.io/badge/platform-Windows%20%7C%20macOS-1f2432?style=flat-square" alt="Windows and macOS" />
</p>

<p align="center">
  <a href="https://github.com/Qaether/audio2text/releases/tag/v0.1.0"><strong>Download Windows App (v0.1.0 Portable ZIP)</strong></a>
  &nbsp;·&nbsp;
  <a href="#installation">Install from Source</a>
  &nbsp;·&nbsp;
  <a href="#api-key--configuration">API Key Setup</a>
  &nbsp;·&nbsp;
  <a href="./ARCHITECTURE.md">Architecture</a>
</p>

---

## Why audio2text?

| | `audio2text` | Typical Local Whisper Apps | Cloud SaaS Meeting Bots |
| :--- | :--- | :--- | :--- |
| **App Size** | **~98 MB** (no multi-GB model downloads) | 3–5 GB+ | Web / Bot |
| **Hardware** | **Any CPU laptop** (no GPU required) | GPU recommended | Cloud |
| **Windows System Audio** | **Built-in WASAPI Loopback** (no virtual cable) | Often requires setup | Bot joins call |
| **Live Translation** | **Real-time (~1.3s avg)** with context refinement | Usually English-only / no live translate | Paid tiers |
| **Pricing & Privacy** | **Free, MIT, BYOK** · 100% local history & notes | Free, local | $15–$30/month, cloud stored |

### Transparent BYOK Cost Estimate

You pay OpenAI directly only for what you use (no middleman markup or monthly subscription):

- **File transcription (`gpt-transcribe`):** ~$0.0045 / min (~**$0.27 / hour**)
- **Live streaming STT (`gpt-live-transcribe` / Realtime):** ~$0.017 / min (~**$1.00 / hour**)
- **Live translation (`gpt-6-luna`) + Meeting Notes (`gpt-6.1-terra`):** pennies per meeting

---

- Roadmap & Design: [DEVELOPMENT_PLAN.md](./DEVELOPMENT_PLAN.md)
- Architecture Principles: [ARCHITECTURE.md](./ARCHITECTURE.md)
- Progress & Verification Log: [COMPLETED.md](./COMPLETED.md)

---

## Features

- **Phase 1 — Audio File → Original Transcript (`audio2text`):**
  - Supports `mp3`, `wav`, `m4a`, `flac`, `ogg`, `webm`, `mp4`, etc. via `PyAV` (no separate system `ffmpeg` installation required).
  - Automatic silence-aware chunking for long recordings and OpenAI's 25 MB upload limit.
  - Exports to `TXT`, `SRT`, `VTT`, and `JSON` (single file or batch folder).
- **Phase 2 — Real-Time Capture, Streaming Translation & Meeting Notes:**
  - OS-isolated live audio capture (Windows WASAPI Loopback + mic with PyAV 24 kHz anti-aliasing resampling, macOS mic + virtual audio such as BlackHole) with **OpenAI Realtime Transcription WebSocket** (`semantic_vad`, live partial captions, live audio level meter & elapsed timer).
  - Joint ASR error-correcting translation (`gpt-6-luna`), adaptive sentence refinement, and structured Markdown meeting notes (`gpt-6.1-terra`) with extensible templates (`Standard Meeting`, `Daily Standup`, `Project Sync`, `Client / Sales Call`, `Lecture / Study`, or custom styles) and one-click **Regenerate**.
- **Phase 3 — Local Web UI, Settings & Desktop App:**
  - Adaptive local FastAPI + WebSocket Web UI with a 1-row quick control bar (`localStorage` preference memory), full-width live caption workspace (`A-/A+`, `Translation Only`, click-to-copy, smart auto-scroll `↓ Latest`), rendered Markdown notes (`Preview | Raw`), in-app OpenAI API Key setup, and live OpenAI model discovery (`GET /v1/models`).
  - Lightweight `pywebview` desktop app wrapper with branded app icon, native OS Save dialog, and `--always-on-top` / `--overlay` mini caption bar mode.
- **Phase 4 & 5 — Multi-Speaker Diarization & Local History Archive:**
  - Standalone `diarization/` plugin (`AcousticDiarizer` + optional `pyannote.audio`) and `history/` local JSON archive with AI auto-title, search, inline title & speaker renaming, per-item quick delete, `Clear All`, and multi-format re-export.
- **Modular by Design:** Every component (`audio`, `providers`, `formatters`, `realtime`, `translator`, `summarizer`, `diarization`, `history`, `settings_store`, `web`, `desktop`) can be imported and reused independently.

---

## Installation

Requires Python 3.12 and [`uv`](https://docs.astral.sh/uv/) (automatically installed by the setup scripts below).

### One-Click Setup & Desktop Shortcuts (Recommended)

**Windows (PowerShell):**
```powershell
git clone https://github.com/Qaether/audio2text.git
cd audio2text
powershell -ExecutionPolicy Bypass -File .\scripts\install_windows.ps1
```
This installs dependencies, creates `.env.local` if missing, and adds a console-free **`audio2text`** shortcut to your Desktop (Mini Caption Mode is built into the top bar).

To update later:
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\update_windows.ps1
```

**macOS / MacBook (Terminal):**
```bash
git clone https://github.com/Qaether/audio2text.git
cd audio2text
bash ./scripts/install_macos.sh
```
This installs dependencies, creates `.env.local` if missing, and creates a double-click **`audio2text.command`** launcher on your Desktop.
*(Optional: To capture remote meeting speaker audio on macOS, install a virtual audio driver once: `brew install blackhole-2ch`.)*

To update later:
```bash
bash ./scripts/update_macos.sh
```

### Manual Installation

```bash
# Core Phase 1 module only
uv sync --python 3.12

# Full installation (Phase 1–3: realtime capture, Web UI, desktop wrapper)
uv sync --python 3.12 --all-extras
```

---

## API Key & Configuration

### Option 1 — Configure Directly Inside the App (Recommended for End Users)

1. Launch `audio2text` (desktop app or web UI).
2. If no key is configured yet, click **`Set API Key →`** on the top banner (or open the **Settings** tab).
3. Paste your OpenAI API key (`sk-...`) and click **`Save`** (and optionally **`Test Connection`**).
   - Saved keys are masked as `********************` in the UI and take effect immediately without restarting.
   - **Storage location:**
     - Source/dev run: `<repo>/.env.local`
     - Standalone `.exe` build: `%APPDATA%\audio2text\.env.local` (Windows) or `~/Library/Application Support/audio2text/.env.local` (macOS)

### Option 2 — Manual `.env.local` File

Place your `OPENAI_API_KEY` in **`.env.local`** in the project root directory (`audio2text/.env.local`):

```dotenv
OPENAI_API_KEY=sk-...
```

- If `.env.local` does not exist yet, copy `.env.example` to `.env.local` (the one-click installer scripts do this automatically).
- **Precedence order (highest → lowest):**
  1. System environment variable (`OPENAI_API_KEY`)
  2. `.env.local` *(recommended for per-machine local setup)*
  3. `.env`
- **Security:** `.env.local`, `.env`, and `.audio2text_settings.json` are excluded in `.gitignore`. Your API key is never committed to Git, never saved into `settings.json`, and never returned in raw form to the browser.
- **Default Target Languages:** Korean (`ko`), English (`en`), Chinese (`zh`), Japanese (`ja`), French (`fr`), Spanish (`es`), and German (`de`) are built into the Settings and session dropdowns — plus `Custom...` accepts any ISO 639-1 language code.

---

## Standalone Windows Executable (Build & Distribution)

You can package `audio2text` into a standalone Windows executable so others can run it **without installing Python or `uv`**.

### Build the Executable (PyInstaller)

```powershell
# Recommended: fast-starting folder bundle + portable ZIP (~98 MB)
powershell -ExecutionPolicy Bypass -File .\scripts\build_windows.ps1
# Outputs:
#   dist\audio2text\audio2text.exe
#   dist\audio2text-windows-x64.zip

# Optional: single standalone audio2text.exe file (no ZIP/folder needed, ~3–5s slower startup)
powershell -ExecutionPolicy Bypass -File .\scripts\build_windows.ps1 -OneFile
# Output:
#   dist\audio2text.exe
```

### How to Distribute to Other Users

- **Portable ZIP (`dist\audio2text-windows-x64.zip`) — Recommended:**
  - Share the ZIP file directly (Google Drive, OneDrive, Slack, or **GitHub Releases**).
  - *Note:* In `--onedir` mode, `dist\audio2text\audio2text.exe` requires its sibling `_internal` folder, so always distribute the full ZIP rather than copying the `.exe` alone.
- **Single `.exe` (`-OneFile`):**
  - Share `dist\audio2text.exe` directly — no extraction required.
- **End-User Quick Start (3 Steps):**
  1. Extract `audio2text-windows-x64.zip` and double-click **`audio2text.exe`**.
  2. On first launch, if Windows SmartScreen ("Windows protected your PC") appears for an unsigned personal build, click **`More info` → `Run anyway`**.
  3. Click **`Set API Key →`** in the top banner, paste your own OpenAI API key, and click **`Save`**.
- **User Data Isolation:** The build never includes the developer's `.env.local` or meeting history. Each user's API key, settings, and history are stored privately in `%APPDATA%\audio2text\`.

### Default OpenAI Models

| Role | Default Model | Environment Variable |
| :--- | :--- | :--- |
| Speech-to-Text (STT) | `gpt-transcribe` | `AUDIO2TEXT_OPENAI_MODEL` |
| Translation LLM | `gpt-6-luna` | `AUDIO2TEXT_OPENAI_TRANSLATE_MODEL` |
| Meeting Notes LLM | `gpt-6.1-terra` | `AUDIO2TEXT_OPENAI_SUMMARY_MODEL` |

You can switch models (including any model available on your OpenAI account) at any time from the **Settings** tab in the Web UI without restarting the server.

---

## Usage

### 1. Desktop App / Web UI

Double-click the Desktop shortcut created by the installer, or run manually:

```bash
# Local Web UI (opens in default browser)
uv run audio2text-web --open

# Desktop App window
uv run audio2text-app --browser-fallback

# Always-on-top mini caption overlay for live meetings
uv run audio2text-app --always-on-top --overlay --browser-fallback
```

### 2. CLI — Audio File Transcription (Phase 1)

```bash
# Single file (export TXT + SRT)
uv run audio2text meeting.m4a --lang auto --format txt,srt --output ./outputs

# Specify Japanese source language with speaker diarization
uv run audio2text meeting_ja.mp3 --lang ja --diarize --format json --output ./outputs

# Batch-convert an entire folder
uv run audio2text ./recordings --format txt,srt
```

### 3. Standalone Python Modules

Each module can be detached and used independently via clean data contracts:

```python
# 1. Audio Loader / Chunker
from audio2text.audio import AudioLoader
samples, info = AudioLoader().load_pcm("meeting.mp3")

# 2. STT Transcription (Phase 1)
from audio2text import Transcriber, TranscribeConfig
result = Transcriber(TranscribeConfig.from_env(language="en")).transcribe("meeting.m4a")

# 3. Translation (Phase 2)
from audio2text.translator import create_translator
translated = create_translator().translate_text(
    "Let's confirm the launch date.",
    target_language="ko",
)

# 4. Meeting Notes Summarizer (Phase 2)
from audio2text.summarizer import create_summarizer
memo = create_summarizer().summarize(result, target_language="ko", template="project_sync")
print(memo.to_markdown())
```

---

## Testing

Unit and integration tests run fully offline without external network calls or model downloads:

```bash
uv run pytest
```
