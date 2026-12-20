#!/usr/bin/env bash
# audio2text macOS(MacBook) 원클릭 설치 및 바탕화면 더블클릭 실행기 생성 스크립트

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

echo "[1/4] 프로젝트 경로 확인: ${REPO_ROOT}"

# 1. uv 설치 확인 및 자동 설치
if ! command -v uv >/dev/null 2>&1; then
  echo "[1/4] uv가 설치되어 있지 않아 자동 설치합니다..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${HOME}/.local/bin:${PATH}"
  if ! command -v uv >/dev/null 2>&1; then
    echo "[오류] uv를 찾을 수 없습니다. 터미널을 다시 열고 재실행해 주세요." >&2
    exit 1
  fi
fi

# 2. Python 3.12 가상환경 및 전체 의존성 설치
echo "[2/4] Python 3.12 가상환경 및 패키지를 동기화합니다..."
uv sync --python 3.12 --all-extras

# 3. .env.local 준비 (기존 파일 보존)
if [[ ! -f "${REPO_ROOT}/.env.local" && -f "${REPO_ROOT}/.env.example" ]]; then
  cp "${REPO_ROOT}/.env.example" "${REPO_ROOT}/.env.local"
  echo "[3/4] .env.local을 생성했습니다. OpenAI 사용 시 OPENAI_API_KEY를 입력해 주세요."
else
  echo "[3/4] 기존 .env.local 설정을 유지합니다."
fi

# 4. 바탕화면 더블클릭 실행기(.command) 생성
echo "[4/4] 바탕화면에 더블클릭 실행기를 생성합니다..."
DESKTOP_DIR="${HOME}/Desktop"
mkdir -p "${DESKTOP_DIR}"

APP_CMD="${DESKTOP_DIR}/audio2text.command"
cat > "${APP_CMD}" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd "${REPO_ROOT}"
exec "${REPO_ROOT}/.venv/bin/audio2text-app" --browser-fallback --env-dir "${REPO_ROOT}"
EOF
chmod +x "${APP_CMD}"

OVERLAY_CMD="${DESKTOP_DIR}/audio2text_자막미니창.command"
cat > "${OVERLAY_CMD}" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd "${REPO_ROOT}"
exec "${REPO_ROOT}/.venv/bin/audio2text-app" --always-on-top --overlay --browser-fallback --env-dir "${REPO_ROOT}"
EOF
chmod +x "${OVERLAY_CMD}"

echo "  -> 생성 완료: ${APP_CMD}"
echo "  -> 생성 완료: ${OVERLAY_CMD}"
echo ""
echo "설치가 완료되었습니다! 바탕화면의 audio2text.command를 더블클릭해 실행하세요."
echo "(참고) MacBook에서 온라인 회의 상대방 스피커 소리도 캡처하려면 'brew install blackhole-2ch' 설치를 권장합니다."
