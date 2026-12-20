#!/usr/bin/env bash
# One-click macOS (MacBook) installer and Desktop double-click launcher creator

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

echo "[1/4] Repository root: ${REPO_ROOT}"

if ! command -v uv >/dev/null 2>&1; then
  echo "[1/4] uv not found. Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${HOME}/.local/bin:${PATH}"
  if ! command -v uv >/dev/null 2>&1; then
    echo "[Error] uv was installed but is not on PATH. Reopen Terminal and re-run." >&2
    exit 1
  fi
fi

echo "[2/4] Syncing Python 3.12 environment and dependencies..."
uv sync --python 3.12 --all-extras

if [[ ! -f "${REPO_ROOT}/.env.local" && -f "${REPO_ROOT}/.env.example" ]]; then
  cp "${REPO_ROOT}/.env.example" "${REPO_ROOT}/.env.local"
  echo "[3/4] Created .env.local. Add your OPENAI_API_KEY there to enable OpenAI cloud models."
else
  echo "[3/4] Keeping existing .env.local configuration."
fi

echo "[4/4] Creating Desktop launchers..."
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

OVERLAY_CMD="${DESKTOP_DIR}/audio2text_mini_captions.command"
cat > "${OVERLAY_CMD}" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd "${REPO_ROOT}"
exec "${REPO_ROOT}/.venv/bin/audio2text-app" --always-on-top --overlay --browser-fallback --env-dir "${REPO_ROOT}"
EOF
chmod +x "${OVERLAY_CMD}"

echo "  -> Created: ${APP_CMD}"
echo "  -> Created: ${OVERLAY_CMD}"
echo ""
echo "Setup complete! Double-click audio2text.command on your Desktop to launch."
echo "(Tip) To capture remote meeting speaker audio on macOS, run: brew install blackhole-2ch"
