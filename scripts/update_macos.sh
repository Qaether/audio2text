#!/usr/bin/env bash
# audio2text macOS(MacBook) 원클릭 업데이트 스크립트

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

echo "[1/2] GitHub에서 최신 코드를 받아옵니다..."
git pull --ff-only

echo "[2/2] 의존성을 최신 상태로 동기화합니다..."
uv sync --python 3.12 --all-extras

echo "업데이트가 완료되었습니다!"
