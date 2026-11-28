#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
FACEFUSION_DIR="${FACEFUSION_DIR:-$HOME/Code/FaceFusion}"
FACEFUSION_PYTHON="${FACEFUSION_PYTHON:-python3.12}"
FACEFUSION_REVISION=decc6c9d8f8e014878624452c6e8fe208726b4ec
if [[ "$(uname -s)" != Darwin || "$(uname -m)" != arm64 ]]; then
  echo 'This profile requires Apple Silicon running native ARM64 macOS.' >&2
  exit 1
fi
for binary in git ffmpeg ffprobe; do
  command -v "$binary" >/dev/null || { echo "Missing $binary" >&2; exit 1; }
done
"$FACEFUSION_PYTHON" -c 'import platform,sys; sys.exit(0 if platform.machine()=="arm64" and sys.version_info >= (3,12) else "Use ARM64 Python 3.12+ without Rosetta.")'
if [[ ! -d "$FACEFUSION_DIR" ]]; then
  mkdir -p "$(dirname "$FACEFUSION_DIR")"
  git clone --branch 3.9.2 --depth 1 https://github.com/facefusion/facefusion.git "$FACEFUSION_DIR"
fi
if [[ "$(git -C "$FACEFUSION_DIR" rev-parse HEAD)" != "$FACEFUSION_REVISION" ]]; then
  echo 'Existing FaceFusion checkout is a different version; use a separate FACEFUSION_DIR.' >&2
  exit 1
fi
git -C "$FACEFUSION_DIR" diff --quiet HEAD -- || { echo 'FaceFusion source has local edits.' >&2; exit 1; }
"$FACEFUSION_PYTHON" -m venv "$FACEFUSION_DIR/.venv"
"$FACEFUSION_DIR/.venv/bin/python" -m pip install -r "$FACEFUSION_DIR/requirements.txt"
if [[ "${1:-}" == --download-models ]]; then
  # Downloads use upstream URLs and hash checks. No inference or hosted API call.
  "$FACEFUSION_DIR/.venv/bin/python" "$PWD/facefusion_runtime.py" "$FACEFUSION_DIR"
else
  echo 'Runtime installed. Run bash setup-facefusion.sh --download-models to provision weights.'
fi
