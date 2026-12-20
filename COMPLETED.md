# COMPLETED.md — 개발 완료 현황

이 파일은 `audio2text` 프로젝트의 단계별 완료 상태와 검증 기록을 관리합니다. 작업이 완료되고 테스트가 통과할 때마다 이 문서를 업데이트합니다.

---

## 요약

| 단계 | 상태 | 진행률 |
| :--- | :---: | :---: |
| **Phase 0: 프로젝트 기획 및 문서화** | ✅ 완료 | 4 / 4 |
| **Phase 1: 오디오 파일 → 원문 텍스트 추출 모듈 (`audio2text`)** | ✅ 완료 | 8 / 8 |
| **Phase 2: 실시간 오디오 캡처 · 번역 · 미팅 메모 모듈** | ✅ 완료 | 3 / 3 |
| **Phase 3: 로컬 웹 UI 및 데스크톱 앱 패키징** | ✅ 완료 | 2 / 2 |
| **Phase 4: 다중 화자 분리 플러그인 모듈 (`diarization`)** | ⬜ 대기 | 0 / 1 |

---

## Phase 0 — 프로젝트 기획 및 문서화

- [x] 요구사항 인터뷰 및 전체 모듈형 방향 확정 (2026-12-20)
- [x] [DEVELOPMENT_PLAN.md](./DEVELOPMENT_PLAN.md) 작성 — 단계별 로드맵 및 상세 설계 (2026-12-20)
- [x] [ARCHITECTURE.md](./ARCHITECTURE.md) 작성 — 아키텍처 원칙 및 기술 스택 기준 (2026-12-20)
- [x] [GEMINI.md](./GEMINI.md) 작성 — 개발 시 필수 준수 규칙 정의 (2026-12-20)

---

## Phase 1 — 오디오 파일 → 원문 텍스트 추출 모듈 (`audio2text`)

- [x] **1.1** `uv` 기반 프로젝트 초기화 (`pyproject.toml`, Python 3.12.10, `.gitignore`, `.env.example`, `.env.local`) (2026-12-20)
- [x] **1.2** 공통 데이터 모델·설정·예외 계층 구현 (`models.py`, `config.py`, `exceptions.py`) (2026-12-20)
- [x] **1.3** 오디오 로더 및 무음 경계 기반 자동 청커 구현 (`audio/loader.py`, `audio/chunker.py`) (2026-12-20)
- [x] **1.4** STT 프로바이더 구현 (`providers/base.py`, `local_whisper.py`, `openai_api.py`, `hybrid.py`) (2026-12-20)
- [x] **1.5** 출력 포매터 구현 (`formatters/export.py` — TXT, SRT, VTT, JSON) (2026-12-20)
- [x] **1.6** 고수준 파사드 및 CLI 구현 (`pipeline.py`, `cli.py`, `__init__.py`, `README.md`) (2026-12-20)
- [x] **1.7** 단위 테스트 작성 및 `uv run pytest` 전체 통과 (Phase 1 19/19 통과) (2026-12-20)
- [x] **1.8** 로컬 `faster-whisper` (`tiny`, CPU `int8`) 실제 음성 WAV 스모크 테스트 통과 (`"Hello everyone. Welcome to the project meeting."` 정확 추출) (2026-12-20)

---

## Phase 2 — 실시간 오디오 캡처 · 번역 · 미팅 메모 모듈

- [x] **2.1** OS별 실시간 오디오 캡처 어댑터 및 스트리밍 엔진 (`realtime/`: `EnergyVAD`, `SoundDeviceMicCapture`, `WindowsWASAPILoopbackCapture`, `MacOSLoopbackCapture`, `DualChannelCapture`, `SyntheticCaptureBackend`, `RealtimeTranscriber`) (2026-12-20)
- [x] **2.2** 독립 번역 모듈 (`translator/`: `TranslationProvider`, `OpenAITranslator`, `OllamaTranslator`, `HybridTranslationProvider`, `create_translator`) (2026-12-20)
- [x] **2.3** 독립 미팅 메모 생성 모듈 (`summarizer/`: `MeetingMemo`, `OpenAISummarizer`, `OllamaSummarizer`, `ExtractiveOfflineSummarizer`, `HybridSummarizerProvider`, `create_summarizer`) (2026-12-20)

---

## Phase 3 — 로컬 웹 UI 및 데스크톱 앱 패키징

- [x] **3.1** 로컬 웹 앱 (`web/`: FastAPI REST + `/ws/meeting` WebSocket, `MeetingSessionManager`, 오프라인 완결형 정적 UI `index.html`/`styles.css`/`app.js`, `audio2text-web` CLI) (2026-12-20)
- [x] **3.2** 데스크톱 래핑 (`desktop/launcher.py`: `EmbeddedWebServer`, `pywebview` 네이티브 창 및 `--always-on-top` / `--overlay` 미니 자막창 지원, `audio2text-app` CLI) (2026-12-20)

---

## Phase 4 — 다중 화자 분리 플러그인 모듈 (`diarization`)

- [ ] **4.1** 다중 화자 분리 독립 모듈 구현 및 `TranscriptSegment.speaker` 연동

---

## 완료 이력 로그

| 날짜 | 항목 | 비고 / 검증 결과 |
| :--- | :--- | :--- |
| 2026-12-20 | Phase 0 문서 체계 수립 | `DEVELOPMENT_PLAN.md`, `ARCHITECTURE.md`, `GEMINI.md`, `COMPLETED.md` 역할 분리 완료 |
| 2026-12-20 | Phase 1 완료 | `uv run pytest` 19/19 통과, `faster-whisper` 로컬 오프라인 실제 WAV 스모크 테스트 통과 |
| 2026-12-20 | Phase 2 완료 | `realtime`, `translator`, `summarizer` 독립 모듈 구현 및 `uv run pytest` 29/29 통과 |
| 2026-12-20 | Phase 3 완료 | 로컬 웹 UI(REST+WS), `pywebview` 데스크톱 래퍼 구현, `uv run pytest` 전체 **32/32 통과 (경고 0건)** 및 CLI 3종(`audio2text`, `audio2text-web`, `audio2text-app`) 정상 동작 확인 |
| 2026-12-20 | OpenAI 최신 모델 마이그레이션 | 2027년 초 종료 예정(`whisper-1`, `gpt-4o/4.1`, 초기 `gpt-5`) 대비 STT `gpt-transcribe`, 번역 `gpt-5.4-nano`, 미팅 메모 `gpt-5.4-mini`로 기본값 업그레이드 및 GPT-5 파라미터 호환성 반영 |
| 2026-12-20 | 브라우저 E2E 기능 테스트 완료 | Chrome(`http://127.0.0.1:8765`)에서 1~4단계 전체 PASS: 초기 로딩·자막 미니모드·실시간 회의(마이크 시작/종료)·`Aerotech.m4a`(15분 31초, 2청크 자동 분할) OpenAI `gpt-transcribe` + `gpt-5.4-nano` 번역 + `gpt-5.4-mini` 미팅 메모 + TXT/SRT/VTT/JSON/MD 내보내기 확인(콘솔·네트워크 오류 0건). 테스트 중 발견한 2건의 버그(`unknown` 세그먼트 언어 정규화, 무발화 종료 시 메모 안내 초기화) 즉시 수정 및 `uv run pytest` 32/32 통과 |
| 2026-12-20 | 독립 Settings 모듈 & 실시간 번역 지연 최적화 | [settings_store.py](./src/audio2text/settings_store.py) + 웹 UI `설정` 탭(`GET/PUT /api/settings`, `POST /api/settings/reset`) 추가. 실시간 지연 4종 최적화(비동기 병렬 번역 + 원문 즉시 스트리밍, OpenAI 인메모리 WAV PCM 전송, `gpt-5.4` `reasoning_effort='none'`, VAD 0.45s/6s 기본값 및 UI 튜닝). `uv run pytest` **34/34 통과** |
| 2026-12-20 | SaaS형 상단 바 재배치 & 화면 초기화 기능 | 3단 상단 바(좌: 로고/상태 · 중: 세그먼트 탭 · 우: 모델 칩/화면 초기화/미니모드/설정) 개편, `POST /api/meeting/reset` 및 WebSocket `reset` 동기화 추가, `uv run pytest` 34/34 통과 |
| 2026-12-20 | OpenAI 계정 모델 실시간 조회 & 드롭다운 선택 UI | `discover_openai_models()` (`/v1/models` 실시간 조회 + 추천 프리셋 13+종 병합) 및 `<select>` + `<optgroup>` + `직접 입력...` UI 적용, `uv run pytest` **35/35 통과** |
| 2026-12-20 | 상단 바 아이콘 전용화 & 호버 툴팁 적용 | [GEMINI.md](./GEMINI.md) 규칙 2.6 추가, 상단 바 불필요 텍스트 제거 후 SVG 아이콘 버튼(연결 상태·모델·화면 초기화·미니모드·설정) + 커스텀 호버 툴팁 적용 |
| 2026-12-20 | GPT-6 세대 기본 모델 업그레이드 | OpenAI 공식 모델 문서 비교 후 STT `gpt-transcribe` 유지, 번역 `gpt-6-luna`($0.10/$0.50), 미팅 메모 `gpt-6.1-terra`($1.00/$5.00)로 기본값·프리셋 업그레이드 및 실호출 검증 완료 |
| 2026-12-21 | Windows/macOS 원클릭 설치·더블클릭 런처 | `scripts/install_windows.ps1`, `launch_windows.vbs`, `update_windows.ps1`, `install_macos.sh`, `update_macos.sh`, `.gitattributes` 추가 및 `pythonw` 헤드리스 안전 처리 반영 |
