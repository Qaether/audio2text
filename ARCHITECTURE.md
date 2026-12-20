# ARCHITECTURE.md — Architecture Principles & Tech Stack

This document defines the permanent architectural principles and technical stack decisions maintained across all phases (Phases 1–4) of `audio2text`. For roadmap milestones and implementation details, see [DEVELOPMENT_PLAN.md](./DEVELOPMENT_PLAN.md).

---

## 1. Core Architectural Principles

### 1.1 Complete Modularity (Plug-and-Play)
- Each capability (`audio`, `providers`, `formatters`, `realtime`, `translator`, `summarizer`, `settings_store`, `web`, `desktop`, and future `diarization`) operates as an independent subpackage.
- Modules exchange data exclusively through shared data contracts (`AudioInfo`, `TranscriptSegment`, `TranscriptResult`, `TranslatedSegment`, `MeetingMemo`).
- Each module keeps a single responsibility (e.g., Phase 1 STT extracts original-language text only without mixing translation or summarization logic).

### 1.2 Hybrid (Offline + Online) Abstraction
- Core functionality must continue working in air-gapped or offline meeting environments.
- Every AI-backed layer (STT, translation, summarization) sits behind an abstract interface (`ABC`), enabling seamless switching and automatic fallback between **local engines** and **cloud APIs**.

### 1.3 Extensible Multilingual Support
- Default target language presets cover **Korean (`ko`), English (`en`), Chinese (`zh`), Japanese (`ja`), French (`fr`), Spanish (`es`), and German (`de`)**, configurable in Settings and per-session UI.
- Language validation never restricts users to a closed enum — any valid 2-letter ISO 639-1 code (plus `auto` for input detection) is accepted.

### 1.4 Speaker Diarization Readiness
- Multi-speaker diarization is planned as an independent plugin module (Phase 4).
- `TranscriptSegment.speaker: str | None = None` is reserved from Phase 1 (and populated with `me` / `remote` during Phase 2 dual-channel online meetings) so future diarization plugs in without breaking contracts.

### 1.5 Cross-Platform (Windows / macOS) Isolation
- Core logic and the local Web UI remain OS-agnostic.
- OS-specific audio capture (Windows WASAPI Loopback vs. macOS virtual audio drivers such as BlackHole) is isolated behind capture adapter classes in `realtime/`.

---

## 2. Technology Stack & Rationale

| Layer | Technology | Rationale |
| :--- | :--- | :--- |
| **Packaging / Runtime** | `uv` + `pyproject.toml` (`src/` layout), **Python 3.12** | Fast reproducible environments and reliable native wheel support for `faster-whisper`, `ctranslate2`, and `PyAV` |
| **Audio Decoding / Chunking** | `PyAV` (`av`) | Bundles FFmpeg libraries so `mp3`, `wav`, `m4a`, `flac`, `ogg`, `webm`, `mp4` work without separate system `ffmpeg` installation |
| **Local STT** | `faster-whisper` | Offline CTranslate2 execution, strong multilingual accuracy, automatic CPU `int8` / CUDA `float16` selection, built-in VAD |
| **Cloud STT / LLM** | Official `openai` Python SDK | Latest GPT-6 & transcription lineup (`gpt-transcribe`, `gpt-6-luna`, `gpt-6.1-terra`) with live `/v1/models` discovery |
| **Local LLM / Offline Fallback** | `Ollama` HTTP API (`httpx`) + deterministic extractive summarizer | 100% offline translation & guaranteed offline meeting notes even without an LLM server running |
| **Local Web UI & Desktop App** | FastAPI + WebSocket + zero-CDN static frontend + `pywebview` | Cross-platform (Windows & macOS), offline-ready, icon-first UI, and always-on-top mini caption window without UI rewrites |
| **Testing** | `pytest` (`uv run pytest`) | Fast offline unit and integration tests using mocks, synthetic WAV audio, and FastAPI `TestClient` |
