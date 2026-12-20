# audio2text

온/오프라인 회의 음성을 인식·번역하고 회의 종료 후 구조화된 미팅 메모를 생성하는 **완전 모듈형 하이브리드(로컬 `faster-whisper` + `OpenAI API`)** Python 시스템입니다.

- 전체 로드맵: [DEVELOPMENT_PLAN.md](./DEVELOPMENT_PLAN.md)
- 아키텍처 원칙: [ARCHITECTURE.md](./ARCHITECTURE.md)
- 개발 완료 현황: [COMPLETED.md](./COMPLETED.md)

---

## 설치

Python 3.12 및 [`uv`](https://docs.astral.sh/uv/)를 권장합니다. (시스템 `ffmpeg` 별도 설치 불필요)

### 원클릭 설치 및 바탕화면 아이콘 생성 (Windows / MacBook 추천)

**Windows (PowerShell):**
```powershell
git clone https://github.com/Qaether/audio2text.git
cd audio2text
powershell -ExecutionPolicy Bypass -File .\scripts\install_windows.ps1
```
→ 바탕화면에 **`audio2text`**(전체 앱) 및 **`audio2text 자막 미니창`**(항상 위 오버레이) 바로가기가 생성됩니다. 이후 `uv` 없이 더블클릭으로 바로 실행하세요.
업데이트 시: `powershell -ExecutionPolicy Bypass -File .\scripts\update_windows.ps1`

**MacBook (터미널):**
```bash
git clone https://github.com/Qaether/audio2text.git
cd audio2text
bash ./scripts/install_macos.sh
```
→ 바탕화면에 더블클릭 실행기 **`audio2text.command`** / **`audio2text_자막미니창.command`**가 생성됩니다.
업데이트 시: `bash ./scripts/update_macos.sh`
*(MacBook에서 온라인 회의 상대방 스피커 소리도 캡처하려면 `brew install blackhole-2ch` 1회 설치)*

### 수동 설치

```powershell
# Phase 1 핵심 모듈만 설치
uv sync --python 3.12

# Phase 1~3 전체 (실시간 캡처 + 로컬 웹 UI + 데스크톱 래퍼) 설치
uv sync --python 3.12 --all-extras
```

`.env.local`에 필요 시 `OPENAI_API_KEY`를 설정합니다. 키가 없거나 오프라인 환경일 때는 자동으로 로컬 엔진으로 폴백합니다.

---

## 실행 방법

### 1) Phase 1 — 오디오 파일 원문 추출 (CLI)

```powershell
# 단일 파일 변환 (하이브리드 자동 모드, TXT + SRT 저장)
uv run audio2text meeting.m4a --mode auto --lang auto --format txt,srt --output ./outputs

# 완전 오프라인 로컬 모드 (일본어 지정)
uv run audio2text meeting_ja.mp3 --mode local --lang ja --format json --output ./outputs

# 폴더 일괄 변환
uv run audio2text ./recordings --mode auto --format txt,srt
```

### 2) Phase 3 — 로컬 웹 UI (Windows / macOS 공통)

```powershell
uv run audio2text-web --open
```

### 3) Phase 3 — 데스크톱 앱 ('항상 위' 미니 자막 창 지원)

```powershell
# 전체 데스크톱 앱 실행
uv run audio2text-app

# 회의 중 화면 위에 고정하는 실시간 자막 오버레이 모드
uv run audio2text-app --always-on-top --overlay
```

---

## 독립 모듈 사용 예시 (분리 재사용 가능)

모든 기능은 프로젝트에서 따로 떼어내어 독립적으로 `import`하고 사용할 수 있습니다.

```python
# 1. 오디오 로더 / 청커 단독 사용
from audio2text.audio import AudioLoader, AudioChunker
samples, info = AudioLoader().load_pcm("meeting.mp3")

# 2. STT 원문 추출 모듈 단독 사용 (Phase 1)
from audio2text import Transcriber, TranscribeConfig
result = Transcriber(TranscribeConfig(mode="auto", language="en")).transcribe("meeting.m4a")

# 3. 번역 모듈 단독 사용 (Phase 2)
from audio2text.translator import create_translator
translator = create_translator(mode="auto")
translated = translator.translate_text("Let's confirm the launch date.", target_language="ko")

# 4. 미팅 메모 모듈 단독 사용 (Phase 2)
from audio2text.summarizer import create_summarizer
memo = create_summarizer(mode="auto").summarize(result, target_language="ko")
print(memo.to_markdown())
```

---

## 테스트 실행

```powershell
uv run pytest
```
