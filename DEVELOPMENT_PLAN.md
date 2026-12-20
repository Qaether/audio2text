# audio2text 개발 계획서

> **프로젝트 비전:** 온/오프라인 회의 음성을 실시간으로 인식해 원하는 언어로 즉시 번역 표시하고, 회의 종료 후 미팅 메모를 자동 생성하는 모듈형 AI 회의 어시스턴트

---

## 1. 확정된 요구사항

| 항목 | 결정 내용 |
| :--- | :--- |
| **핵심 설계 원칙** | 모든 기능(`오디오 입력` / `STT` / `번역` / `미팅 메모` / `화자 분리` / `UI`)을 독립 모듈로 분리해 단독 사용 및 자유로운 조합이 가능하도록 설계 |
| **1단계 범위** | **오디오 파일 → 원문 텍스트 추출 모듈(`audio2text`)** 먼저 구현 (번역·실시간·UI는 2~3단계로 확장) |
| **실행 방식 (하이브리드)** | 로컬(`faster-whisper`, 오프라인 대응) + 클라우드(`OpenAI API`)를 동일 인터페이스로 전환 및 자동 폴백 지원 |
| **언어 지원** | 초기 프리셋: 회의 입력 `영어(en) / 일본어(ja) / 중국어(zh)` (+ 자동감지), 최종 타겟 `한국어(ko)` — ISO 639-1 언어 코드 기반으로 모든 언어 확장 가능 |
| **화자 분리** | 1단계 데이터 모델에 `speaker` 필드만 예약하고, 다중 화자 분리 기능은 추후 독립 모듈로 추가 (2단계 온라인 회의에서는 `마이크(나) / 스피커(상대방)` 2채널 분리 지원) |
| **UI 및 OS 전략** | Python 코어 + 로컬 웹 UI(FastAPI + WebSocket)로 Windows/Mac 공통 지원 → 필요 시 `pywebview` 또는 `Tauri`로 '항상 위(Always-on-top)' 데스크톱 앱 래핑 |

---

## 2. 로컬 개발 환경 점검 및 설계 반영

- **Python 환경:** `uv`를 이용해 **Python 3.12** 기반 가상환경 구성 (`faster-whisper` / `ctranslate2` / `PyAV` 바이너리 호환성 확보)
- **하드웨어 대응:** 현재 PC는 CPU 환경이므로 로컬 STT는 `device="auto"` 기본값 적용 (CPU 시 `int8` 양자화 자동 선택, GPU 환경에서는 CUDA `float16` 자동 활성화)
- **오디오 코덱 처리:** 시스템 `ffmpeg`가 없는 환경에서도 동작하도록 `PyAV`(`av`)를 오디오 디코딩·변환 백엔드로 채택 (`mp3`, `wav`, `m4a`, `flac`, `ogg`, `webm`, `mp4` 등 지원)

---

## 3. 전체 모듈형 아키텍처

```mermaid
flowchart LR
    subgraph Input["1. 오디오 입력 모듈"]
        F["파일 로더 & 청커 (Phase 1)"]
        RT["실시간 캡처: 마이크/루프백 (Phase 2)"]
    end

    subgraph Core["2. 핵심 처리 모듈 (교체 가능)"]
        STT["STT 원문 추출 (Phase 1)\nLocal: faster-whisper\nCloud: OpenAI API"]
        DIA["화자 분리 모듈 (Phase 4)\nspeaker 필드 보강"]
        TR["번역 모듈 (Phase 2)\nOpenAI / 로컬 번역기"]
        SUM["미팅 메모 모듈 (Phase 2)\n요약·결정·액션아이템"]
    end

    subgraph Delivery["3. 출력 및 인터페이스"]
        OUT["포매터: TXT / SRT / VTT / JSON (Phase 1)"]
        CLI["Python API & CLI (Phase 1)"]
        WEB["로컬 웹 UI + WebSocket (Phase 3)"]
        DESK["데스크톱 래핑: pywebview/Tauri (Phase 3)"]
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

## 4. 단계별 마스터 로드맵

### Phase 1 — 오디오 파일 → 원문 텍스트 추출 모듈 (`audio2text`) [완료]
- 오디오/영상 파일 로딩, 정규화(16kHz mono), 긴 파일 자동 청킹
- 하이브리드 STT 프로바이더 (`faster-whisper` 로컬 + `OpenAI` 클라우드 + 자동 폴백 라우터)
- 표준 출력 포매터 (`TXT`, `SRT`, `VTT`, `JSON`)
- Python 라이브러리 API 및 터미널 CLI(단일 파일 / 폴더 일괄 처리)
- 단위 테스트 및 로컬 스모크 테스트

### Phase 2 — 실시간 오디오 입력 · 번역 · 미팅 메모 모듈 [완료]
- **`audio_capture` 모듈:** OS별 오디오 캡처 어댑터 분리
  - Windows: WASAPI Loopback(시스템 소리) + 마이크 동시 캡처
  - macOS: 마이크 + 가상 오디오 드라이버(BlackHole) / `ScreenCaptureKit` 연동
  - VAD(Voice Activity Detection) 기반 실시간 발화 단위 청킹 및 `나 / 상대방` 채널 태깅
- **`translator` 모듈:** `TranscriptSegment` 입력 → 타겟 언어 번역 (OpenAI API + 오프라인 로컬 번역기 하이브리드)
- **`summarizer` 모듈:** 회의 종료 시 전체 `TranscriptResult` 기반 마크다운 미팅 메모(핵심 요약, 주요 안건, 결정 사항, 액션 아이템) 자동 생성

### Phase 3 — 로컬 웹 UI 및 데스크톱 앱 패키징 [완료]
- FastAPI + WebSocket 기반 로컬 백엔드 서버
- 브라우저 기반 실시간 번역 자막 뷰어, 언어/모드 전환, 회의 기록 및 마크다운 미팅 메모 뷰어
- 필요 시 기존 웹 UI를 그대로 `pywebview` 또는 `Tauri`로 감싸 **'항상 위(Always-on-top)'** 미니 자막창 데스크톱 앱으로 패키징

### Phase 4 — 다중 화자 분리 플러그인 모듈 (`diarization`)
- 단일 파일/오프라인 회의용 다중 화자 분리 모듈 추가 (`TranscriptSegment.speaker` 필드 채우기)
- 기존 파이프라인 수정 없이 선택적 미들웨어로 결합

---

## 5. Phase 1 상세 설계 (`audio2text`)

### 5.1 디렉터리 구조

```text
audio2text/
├── GEMINI.md                       # 개발 시 필수 준수 규칙
├── ARCHITECTURE.md                 # 아키텍처 원칙 및 기술 스택 기준
├── DEVELOPMENT_PLAN.md             # 단계별 로드맵 및 상세 개발 계획서
├── COMPLETED.md                    # 개발 완료 현황 및 검증 로그
├── pyproject.toml                  # uv 기반 프로젝트 설정, Python 3.12, CLI 엔트리포인트
├── .env.example                    # OPENAI_API_KEY 및 기본 환경변수 템플릿
├── .gitignore
├── README.md                       # 설치 및 Python API / CLI 사용 가이드
├── src/
│   └── audio2text/
│       ├── __init__.py             # 공개 API (Transcriber, TranscribeConfig, TranscriptResult 등)
│       ├── config.py               # 실행 모드(local/openai/auto), 언어 프리셋, 모델 설정
│       ├── settings_store.py       # 독립 런타임 설정(AppSettings/SettingsStore) 및 모델 프리셋 조회
│       ├── models.py               # 모듈 간 공통 데이터 계약 (TranscriptSegment, TranscriptResult, AudioInfo)
│       ├── exceptions.py           # 도메인 예외 계층 (AudioLoadError, ProviderError, OfflineError 등)
│       ├── audio/
│       │   ├── __init__.py
│       │   ├── loader.py           # PyAV 기반 포맷 검증, 메타데이터 추출, 16kHz mono WAV 정규화
│       │   └── chunker.py          # 긴 파일 / OpenAI 25MB 제한 대응 자동 분할 및 타임스탬프 오프셋 관리
│       ├── providers/
│       │   ├── __init__.py
│       │   ├── base.py             # STTProvider 추상 기반 클래스 (ABC/Protocol)
│       │   ├── local_whisper.py    # faster-whisper 구현 (VAD 필터, CPU int8 / CUDA 자동 감지)
│       │   ├── openai_api.py       # OpenAI Audio Transcription API 구현
│       │   └── hybrid.py           # 하이브리드 라우터 (온라인 우선 / 로컬 우선 / 오프라인 자동 폴백)
│       ├── formatters/
│       │   ├── __init__.py
│       │   └── export.py           # TXT, SRT, VTT, JSON 포매터 및 파일 저장
│       ├── realtime/               # [Phase 2] OS별 오디오 캡처(WASAPI/macOS), VAD, 스트리밍 STT
│       │   ├── __init__.py
│       │   ├── models.py
│       │   ├── vad.py
│       │   ├── base.py
│       │   ├── windows_capture.py
│       │   ├── macos_capture.py
│       │   ├── factory.py
│       │   └── stream.py
│       ├── translator/             # [Phase 2] 독립 하이브리드 번역 모듈 (OpenAI + Ollama)
│       │   ├── __init__.py
│       │   ├── models.py
│       │   ├── base.py
│       │   ├── openai_translator.py
│       │   ├── local_translator.py
│       │   └── hybrid.py
│       ├── summarizer/             # [Phase 2] 독립 미팅 메모 생성 모듈 (OpenAI + Ollama + 오프라인 추출)
│       │   ├── __init__.py
│       │   ├── models.py
│       │   ├── base.py
│       │   ├── openai_summarizer.py
│       │   ├── local_summarizer.py
│       │   └── hybrid.py
│       ├── web/                    # [Phase 3] FastAPI + WebSocket 로컬 웹 UI 서버
│       │   ├── __init__.py
│       │   ├── session.py
│       │   ├── server.py
│       │   ├── cli.py
│       │   └── static/             # index.html, styles.css, app.js (오프라인 완결형)
│       ├── desktop/                # [Phase 3] pywebview 데스크톱('항상 위' 자막) 래퍼
│       │   ├── __init__.py
│       │   └── launcher.py
│       ├── pipeline.py             # 고수준 Transcriber 파사드 (단일 파일 / 폴더 일괄 처리)
│       └── cli.py                  # 터미널 CLI (`audio2text`)
└── tests/
    ├── test_models.py              # 데이터 모델 직렬화·검증 테스트
    ├── test_formatters.py          # TXT/SRT/VTT/JSON 출력 및 타임스탬프 포맷 테스트
    ├── test_audio_loader.py        # 합성 WAV 기반 로더·청커 테스트
    ├── test_providers.py           # Mock 기반 OpenAI/Local/Hybrid 폴백 로직 테스트
    ├── test_cli.py                 # CLI 옵션 파싱 및 파일 저장 테스트
    ├── test_realtime.py            # VAD, 2채널 스트리밍, OS 팩토리 테스트
    ├── test_translator.py          # OpenAI/Ollama/Hybrid 번역 및 폴백 테스트
    ├── test_summarizer.py          # OpenAI/Ollama/Extractive 미팅 메모 테스트
    └── test_web_and_desktop.py     # REST/WebSocket 로컬 웹 UI 및 임베디드 서버 테스트
```

### 5.2 핵심 공통 데이터 모델 (`models.py`)

향후 모든 모듈(번역·화자 분리·미팅 메모·UI)이 공유하는 표준 데이터 계약입니다.

- **`AudioInfo`**
  - `path: str | None` — 원본 파일 경로
  - `duration: float` — 재생 길이(초)
  - `sample_rate: int` — 샘플레이트
  - `channels: int` — 채널 수
  - `size_bytes: int` — 파일 크기
- **`TranscriptSegment`**
  - `start: float` / `end: float` — 시작·종료 시각(초)
  - `text: str` — 추출된 원문 텍스트
  - `language: str | None` — 세그먼트 언어 코드 (`en`, `ja`, `zh`, `ko` 등)
  - `speaker: str | None = None` — 향후 화자 분리 / 채널 구분용 예약 필드
  - `confidence: float | None = None` — 신뢰도(지원 프로바이더에서 제공)
- **`TranscriptResult`**
  - `text: str` — 전체 병합 원문
  - `segments: list[TranscriptSegment]` — 타임스탬프 단위 세그먼트 목록
  - `language: str` — 감지 또는 지정된 주 언어
  - `language_probability: float | None` — 언어 감지 확률
  - `duration: float` — 전체 오디오 길이(초)
  - `provider: str` — 사용된 프로바이더 (`local:faster-whisper`, `cloud:openai` 등)
  - `model: str` — 사용된 모델명
  - `source_path: str | None` — 원본 오디오 경로

### 5.3 하이브리드 STT 동작 정책 (`providers/hybrid.py`)

| 모드 | 동작 방식 |
| :--- | :--- |
| **`local`** | 항상 로컬 `faster-whisper` 사용 (100% 오프라인 동작, VAD 필터 적용, CPU `int8` / CUDA `float16` 자동 선택) |
| **`openai`** | 항상 OpenAI Audio API 사용 (기본 `gpt-transcribe` — 최신 현역 세대; 번역 `gpt-6-luna`, 미팅 메모 `gpt-6.1-terra`) |
| **`auto` (기본값)** | `prefer="openai"` 시 OpenAI API 우선 시도 → API 키 미설정·네트워크 단절·연결 오류 시 자동으로 `local`(`faster-whisper`)로 폴백 (`prefer="local"` 설정도 지원) |

- **긴 오디오 자동 분할(`chunker.py`):** OpenAI API의 25MB 제한을 초과하거나 긴 회의 파일일 경우 설정된 시간 단위(기본 10분)로 분할 전송 후, 청크별 오프셋을 타임스탬프에 합산해 단일 `TranscriptResult`로 병합합니다.

### 5.4 언어 설정 (`config.py`)

- 기본 권장 입력 언어 프리셋: `("en", "ja", "zh")` + `"auto"`(자동 감지)
- 최종 번역 타겟 기본값(2단계 대비 설정 예약): `"ko"`
- 언어 검증은 고정 목록에 가두지 않고 모든 표준 ISO 639-1 코드를 허용하여 향후 어떤 언어로도 즉시 확장 가능합니다.

### 5.5 사용 예시

**Python API:**
```python
from audio2text import Transcriber, TranscribeConfig

config = TranscribeConfig(
    mode="auto",      # "auto" | "local" | "openai"
    language="auto",  # "auto" | "en" | "ja" | "zh" | "ko" | 임의 ISO-639-1 코드
)
transcriber = Transcriber(config)
result = transcriber.transcribe("meeting_en.m4a")

print(result.language, result.provider)
print(result.text)
```

**CLI:**
```powershell
# 단일 파일 변환 (오프라인 로컬 모드, 일본어 지정, TXT + SRT 저장)
uv run audio2text meeting.mp3 --mode local --lang ja --format txt,srt --output ./outputs

# 폴더 일괄 변환 (하이브리드 자동 모드, JSON 저장)
uv run audio2text ./recordings --mode auto --format json
```

---

## 6. 완료 현황 및 검증 추적

단계별 구현 진행률, 체크리스트 및 테스트 검증 기록은 [COMPLETED.md](./COMPLETED.md)에서 단일 소스로 관리합니다.
아키텍처 원칙은 [ARCHITECTURE.md](./ARCHITECTURE.md), 개발 시 준수 규칙은 [GEMINI.md](./GEMINI.md)를 참조합니다.
