#!/usr/bin/env bash
# Launch cmd_eda locally.
#   ./dashboard/run_dashboard.sh            # default port 8501
#   PORT=8600 ./dashboard/run_dashboard.sh  # custom port
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PY:-/Users/dpuriz/Applications/miniconda3/envs/genai/bin/python}"
PORT="${PORT:-8501}"

export DASHBOARD_MODEL_FREE=0
export DASHBOARD_CMD_ONLY=0
export DASHBOARD_REQUIRE_AUTH=0

exec "$PY" -m streamlit run "$HERE/app.py" \
    --server.port "$PORT" \
    --server.address localhost \
    --browser.gatherUsageStats false
