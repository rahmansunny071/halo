#!/usr/bin/env bash
# One venv for the on-device pipeline, outside the repo, then `ondevice.py "$@"`.
#   memory-agent/ondevice/run.sh all                         # base Qwen3-4B, MLX + GGUF
#   memory-agent/ondevice/run.sh all --adapter <lora> --tag trained
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export ONDEVICE_HOME="${ONDEVICE_HOME:-$HOME/Documents/halo/ondevice-models}"
VENV="$ONDEVICE_HOME/.venv"
if [ ! -x "$VENV/bin/python" ]; then
  mkdir -p "$ONDEVICE_HOME"
  uv venv --python 3.12 "$VENV"
  uv pip install --python "$VENV/bin/python" -r "$HERE/requirements.txt"
fi
if [[ " $* " == *" --adapter "* ]]; then
  uv pip install --python "$VENV/bin/python" -r "$HERE/requirements-merge.txt"
fi
exec "$VENV/bin/python" "$HERE/ondevice.py" "$@"
