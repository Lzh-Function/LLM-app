#!/usr/bin/env bash
set -euo pipefail
TASK_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
STRATA_PYTHON="$TASK_DIR/../../strata/terminal/.venv/bin/python"
[[ -x "$STRATA_PYTHON" ]] || STRATA_PYTHON="$TASK_DIR/../../strata/.venv/bin/python"
exec "$STRATA_PYTHON" "$TASK_DIR/../../codex/llama_server.py" qwen-9b "$@"
