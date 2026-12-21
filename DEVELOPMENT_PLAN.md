# DEVELOPMENT_PLAN.md — Roadmap & Implementation Plan

> **Project Vision:** A modular, cross-platform AI meeting assistant that transcribes online/offline meetings in real time, translates speech into any chosen target language, and generates structured Markdown meeting notes when the meeting ends.

---

## 1. Confirmed Requirements

| Area | Decision |
| :--- | :--- |
| **Core Principle** | Every feature (`audio`, `providers`, `formatters`, `realtime`, `translator`, `summarizer`, `settings_store`, `web`, `desktop`, future `diarization`) is built as an independent, detachable module |
| **AI Execution** | Streamlined **OpenAI-native** stack: OpenAI Realtime Transcription WebSocket (`gpt-transcribe` + `semantic_vad` + `far_field` noise reduction), `gpt-6-luna` translation, and `gpt-6.1-terra` meeting notes (lightweight install with zero local GPU requirements) |
| **Multilingual Support** | Target language presets: **Korean (`ko`), English (`en`), Chinese (`zh`), Japanese (`ja`), French (`fr`), Spanish (`es`), German (`de`)** + any ISO 639-1 code via custom input; selectable in Settings and per-session controls |
| **Speaker Diarization** | `TranscriptSegment.speaker` reserved from Phase 1; Phase 2 tags `me` / `remote` via dual-channel capture; multi-speaker diarization deferred to Phase 4 plugin module |
| **UI & OS Strategy** | Python core + offline-capable FastAPI/WebSocket local Web UI (Windows & macOS) wrapped via `pywebview` for native always-on-top mini caption windows |

---

## 2. Architecture Overview

```mermaid
flowchart LR
    subgraph Input["1. Audio Input Modules"]
        F["File Loader & Chunker (Phase 1)"]
        RT["Real-Time Capture: Mic / Loopback (Phase 2)"]
    end

    subgraph Core["2. Pluggable Core Modules"]
        STT["STT Extraction (Phase 1)\nLocal: faster-whisper\nCloud: OpenAI gpt-transcribe"]
        DIA["Diarization Plugin (Phase 4)\nspeaker attribution"]
        TR["Translator (Phase 2)\nOpenAI gpt-6-luna / Ollama"]
        SUM["Meeting Notes (Phase 2)\nOpenAI gpt-6.1-terra / Ollama / Extractive"]
    end

    subgraph Delivery["3. Output & Interfaces"]
        OUT["Formatters: TXT / SRT / VTT / JSON (Phase 1)"]
        CLI["Python API & CLI (Phase 1)"]
        WEB["Local Web UI + WebSocket + Settings (Phase 3)"]
        DESK["Desktop Wrapper: pywebview Overlay (Phase 3)"]
    end

    Input --> STT
    STT --> OUT
    STT -.-> DIA
    STT --> TR
    DIA -.-> TR
    TR --> SUM
    OUT --> CLI
    TR --> WEB
    SUM --> WEB
    WEB --> DESK
```

---

## 3. Master Roadmap

### Phase 1 — Audio File → Original Transcript Module (`audio2text`) [Completed]
- PyAV audio/video decoding, 16kHz mono WAV normalization, and silence-aware automatic chunking
- Hybrid STT providers (`faster-whisper` local + OpenAI `gpt-transcribe` + automatic fallback router)
- Export formatters (`TXT`, `SRT`, `VTT`, `JSON`), Python API facade, and batch CLI
- Offline unit tests and real local `faster-whisper` smoke test

### Phase 2 — Real-Time Capture · Translation · Meeting Notes Modules [Completed]
- **`realtime` module:** OS-isolated capture adapters (Windows WASAPI Loopback + mic, macOS mic + virtual audio), RMS Energy VAD, `me`/`remote` channel tagging, and streaming transcriber
- **`translator` module:** Hybrid OpenAI (`gpt-6-luna`) + local `Ollama` translation with low-latency non-blocking async execution
- **`summarizer` module:** Structured Markdown meeting notes (`Summary`, `Key Points`, `Decisions`, `Action Items`) with OpenAI (`gpt-6.1-terra`) → `Ollama` → offline extractive fallback chain

### Phase 3 — Local Web UI, Settings Store & Desktop Wrapper [Completed]
- Independent **`settings_store`** module for model & target language persistence + live OpenAI `/v1/models` and Ollama discovery
- Offline-capable FastAPI + WebSocket local Web UI with icon-first top navigation bar, hover tooltips, screen reset, full-width responsive layout, and expanded target language selector (`ko`, `en`, `zh`, `ja`, `fr`, `es`, `de`, custom ISO 639-1)
- `pywebview` desktop wrapper with `--always-on-top` and `--overlay` mini caption bar + Windows/macOS one-click install and double-click launcher scripts

### Phase 4 — Multi-Speaker Diarization Plugin (`diarization`) [Completed]
- Standalone plugin module (`diarization/`: `AcousticDiarizer` pure-NumPy offline MFCC/pitch clustering + optional `PyannoteDiarizer` neural adapter + `HybridDiarizerProvider` + `align_speakers`) populating `TranscriptSegment.speaker` for single-file and offline multi-speaker recordings without altering existing pipelines
- Opt-in integration in CLI (`--diarize`, `--num-speakers`, `--diarize-mode`) and Web UI (`Audio File` tab `Identify Speakers`)

### Phase 5 — Local Meeting History Archive & Speaker Rename (`history`) [Completed]
- Standalone `history` module (`HistoryStore`, `MeetingRecord`, `MeetingRecordSummary`) persisting completed live meetings and file transcriptions atomically in `.audio2text_history/` (excluded from Git)
- Full-text keyword search, inline speaker label renaming (`Speaker 1` → real attendee names) with automatic export regeneration (`TXT`/`SRT`/`VTT`/`JSON`/`Markdown`), and dedicated icon-first **History** tab in the Web UI

---

## 4. Directory Layout

```text
audio2text/
├── GEMINI.md                       # Mandatory development rules
├── ARCHITECTURE.md                 # Architecture principles & tech stack
├── DEVELOPMENT_PLAN.md             # Roadmap & design specification
├── COMPLETED.md                    # Completion checklist & verification log
├── README.md                       # English setup & usage guide
├── pyproject.toml                  # uv project configuration & CLI entrypoints
├── .env.example                    # Environment variable template
├── .gitattributes                  # Cross-platform line endings (.sh LF / .ps1 CRLF)
├── scripts/                        # Windows & macOS one-click install, update, launchers
├── src/
│   └── audio2text/
│       ├── __init__.py             # Public Python API
│       ├── config.py               # Env loader, ISO 639-1 validation, language presets
│       ├── settings_store.py       # Standalone SettingsStore & live OpenAI/Ollama discovery
│       ├── models.py               # Shared data contracts (AudioInfo, Segment, Result)
│       ├── exceptions.py           # Domain exception hierarchy
│       ├── audio/                  # PyAV loader & silence-aware chunker
│       ├── providers/              # base, openai_api (OpenAIProvider + factory)
│       ├── formatters/             # TXT, SRT, VTT, JSON exporters
│       ├── realtime/               # OpenAI Realtime WS, EnergyVAD, Windows WASAPI, macOS capture
│       ├── translator/             # OpenAI sliding-context translator
│       ├── summarizer/             # OpenAI structured Markdown meeting notes summarizer
│       ├── diarization/            # Acoustic & optional pyannote multi-speaker diarization plugin
│       ├── history/                # Standalone local JSON meeting archive & speaker rename store
│       ├── web/                    # FastAPI + WebSocket server & zero-CDN static UI
│       ├── desktop/                # pywebview native window & overlay launcher
│       ├── pipeline.py             # High-level Transcriber facade
│       └── cli.py                  # Terminal CLI (`audio2text`)
└── tests/                          # Offline unit & integration test suite
```

---

## 5. Progress Tracking

Live milestone status and verification logs are maintained in [COMPLETED.md](./COMPLETED.md).
