# ARCHITECTURE.md — 아키텍처 원칙 및 기술 기준

이 문서는 프로젝트 전 단계(Phase 1~4)에 걸쳐 유지해야 하는 설계 원칙과 기술 스택 선정 기준을 정의합니다. 단계별 구현 계획은 [DEVELOPMENT_PLAN.md](./DEVELOPMENT_PLAN.md)를 참조하세요.

---

## 1. 핵심 아키텍처 원칙

### 1.1 철저한 모듈 분리 (Plug-and-Play)
- 각 기능(`audio`, `providers`, `formatters`, 향후 `realtime`, `translator`, `summarizer`, `diarization`, `ui`)은 독립 패키지로 동작해야 합니다.
- 모듈 간 데이터 전달은 `models.py`의 공통 데이터 계약(`AudioInfo`, `TranscriptSegment`, `TranscriptResult`)을 통해서만 수행합니다.
- 각 모듈은 단일 책임만 가집니다 (예: STT 모듈은 원문 텍스트 추출에만 집중).

### 1.2 하이브리드(오프라인 + 온라인) 추상화
- 인터넷이 차단된 오프라인 환경에서도 핵심 기능이 동작해야 합니다.
- 모든 AI 의존 계층(STT, 향후 번역·요약)은 추상 인터페이스(`ABC` / `Protocol`) 뒤에 구현하여 **로컬 엔진**과 **클라우드 API**를 설정으로 전환하거나 오프라인 시 자동 폴백할 수 있도록 합니다.

### 1.3 다국어 확장성
- 초기 기본 프리셋은 입력 언어 `en`, `ja`, `zh`(+ `auto`), 최종 번역 타겟 언어 `ko`로 구성합니다.
- 언어 인자는 고정 열거형에 제한하지 않고 모든 ISO 639-1 언어 코드를 수용합니다.

### 1.4 화자 분리 확장 대비
- 다중 화자 분리는 추후 독립 플러그인 모듈(Phase 4)로 추가합니다.
- 기존 인터페이스가 깨지지 않도록 Phase 1부터 `TranscriptSegment.speaker: str | None = None` 필드를 유지합니다.

### 1.5 크로스플랫폼(Windows / macOS) 격리
- 코어 로직과 로컬 웹 UI는 OS 중립적으로 유지합니다.
- OS 종속 기능(Phase 2의 Windows WASAPI Loopback / macOS 가상 오디오 캡처)은 별도 어댑터 계층으로 완전히 격리합니다.

---

## 2. 기술 스택 및 선정 근거

| 영역 | 채택 기술 | 선정 근거 |
| :--- | :--- | :--- |
| **패키지 / 환경 관리** | `uv` + `pyproject.toml` (`src/` 레이아웃), **Python 3.12** | `faster-whisper` / `ctranslate2` / `PyAV` 바이너리 호환성과 빠른 재현 가능 환경 확보 |
| **오디오 디코딩 / 청킹** | `PyAV` (`av`) | 시스템 `ffmpeg` 별도 설치 없이 `mp3`, `wav`, `m4a`, `flac`, `ogg`, `webm`, `mp4` 처리 가능 |
| **로컬 STT** | `faster-whisper` | 오프라인 동작, 다국어(영/일/중/한) 정확도 우수, `device="auto"`(CPU `int8` / CUDA `float16`) 및 VAD 필터 지원 |
| **클라우드 STT** | `openai` 공식 Python SDK | 높은 정확도와 빠른 처리 속도, 향후 번역·미팅 메모 LLM과 단일 벤더로 통합 용이 |
| **로컬 UI / 데스크톱 확장** | FastAPI + WebSocket + 웹 UI → 필요 시 `pywebview` / `Tauri` | Windows/Mac 공통 지원, 오프라인 동작, UI 재개발 없이 '항상 위' 데스크톱 앱 래핑 가능 |
| **테스트** | `pytest` (`uv run pytest`) | 경량 단위 테스트 및 Mock 기반 하이브리드 폴백 검증 |
