#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${REPO_ROOT}"

if [[ -z "${DISPLAY:-}" && -z "${WAYLAND_DISPLAY:-}" ]]; then
	echo "[ERROR] No graphical display detected (DISPLAY/WAYLAND_DISPLAY is empty)."
	echo "Run this script from a desktop terminal, or export DISPLAY before launching GUI."
	exit 1
fi

exec python scripts/GloveCamera_visual.py "$@"