# GEMINI.md — Mandatory Development Rules

This file defines the **top-priority mandatory rules** that AI agents must always follow when working in the `audio2text` repository.

- Roadmap & Detailed Design: [DEVELOPMENT_PLAN.md](./DEVELOPMENT_PLAN.md)
- Architecture Principles & Tech Stack: [ARCHITECTURE.md](./ARCHITECTURE.md)
- Completion & Verification Log: [COMPLETED.md](./COMPLETED.md)

---

## 1. Workflow Rules

1. **Plan Before Implementing:** Before adding major features or making structural changes, explain the plan and get user confirmation first.
2. **Respect Scope:** Never delete existing code or perform unrequested large-scale refactoring.
3. **Git Restrictions:** Never run history-mutating Git commands (`git commit`, `git push`, `git reset`, etc.) without explicit user approval.
4. **Clarify Ambiguity:** When requirements are unclear, ask the user instead of making silent assumptions.

---

## 2. Coding & UI Rules

1. **Language Convention:** Converse with the user in Korean (unless requested otherwise), and write all project documentation, UI labels, code identifiers, comments, docstrings, and error messages in clear **English**.
2. **Strict Type Hints:** Write Python 3.12 standard type hints (`str | None`, `list[...]`) on all public functions, classes, and data models.
3. **Complete Modularity (Detachable & Standalone):** Every feature (audio loading, chunking, each STT provider, formatters, realtime capture, translation, meeting notes, settings store, diarization, web UI, desktop wrapper) must be designed as an independent module that can be detached, imported, executed, and reused standalone. Avoid direct cross-module coupling and shared global state; connect modules strictly through explicit data contracts and protocols.
4. **Mandatory Exception & Error Handling:** Every module and feature must handle foreseeable errors (input validation, file/network I/O, external library exceptions). Never swallow exceptions silently (`pass`); wrap external library exceptions (`openai`, `faster-whisper`, `av`, `httpx`, etc.) in domain exceptions from `exceptions.py` with clear root causes.
5. **No Hardcoding:** Never lock supported languages or model choices to closed hardcoded lists — use configuration objects, ISO 639-1 codes, and extensible presets with custom input support.
6. **Icon-First Top Navigation Bar:** Keep the top bar and toolbars clean without redundant descriptive copy; arrange intuitive icons with instant hover tooltips showing each item's name and status.

---

## 3. Security Rules

1. **Isolate Secrets:** Never write `OPENAI_API_KEY` or any API keys, passwords, or tokens in source code, docs, tests, or UI settings JSON files.
2. **Environment Injection Only:** Read secrets exclusively from `.env.local`, `.env`, or OS environment variables, and keep `.env` / `.env.local` in `.gitignore`.

---

## 4. Testing & Verification Rules

1. **Verify Every Change:** Always run `uv run pytest` after creating or modifying code and report the results.
2. **Offline Unit Tests:** Unit tests must run quickly without internet access or heavy model downloads, using mocks and synthetic WAV audio.
3. **No Unverified Completion:** Never report work as complete if tests were not run or failures remain.

---

## 5. Documentation Sync Rules

1. **Track Completion:** Update [COMPLETED.md](./COMPLETED.md) with completion checkboxes, dates, and verification results after finishing features and tests.
2. **Sync Design Docs:** Keep [DEVELOPMENT_PLAN.md](./DEVELOPMENT_PLAN.md) and [ARCHITECTURE.md](./ARCHITECTURE.md) synchronized whenever architecture or requirements change.
