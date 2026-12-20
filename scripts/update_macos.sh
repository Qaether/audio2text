#!/usr/bin/env bash
# One-click macOS (MacBook) updater for audio2text

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

echo "[1/2] Pulling latest changes from GitHub..."
git pull --ff-only

echo "[2/2] Syncing dependencies..."
uv sync --python 3.12 --all-extras

echo "Update complete!"
