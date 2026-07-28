#!/usr/bin/env bash
# Launch public-safe cmd_eda — same data-exploration
# features as run_dashboard.sh (Data EDA, Trees, Alpha/Beta diversity,
# Sparsity, C2ST on real data), but with every trained-model feature removed:
# no "Real vs models" tabs, no Latent/Training curves/Evaluation plots/Run
# control pages. Intended for sharing with lab members (or hosting publicly)
# without exposing any trained checkpoints.
#
# DASHBOARD_MODEL_FREE=1 does two independent things (belt-and-suspenders):
#   1. app.py hides every model-comparison UI element.
#   2. lib/paths.py redirects OUTPUTS_DIR to a path that never exists, so
#      checkpoints/training curves/eval images are unreadable at the
#      filesystem level even if a future code change reintroduces a UI path
#      to them.
#
#   ./dashboard/run_dashboard_model_free.sh            # default port 8501
#   PORT=8600 ./dashboard/run_dashboard_model_free.sh   # custom port
#   HOST=0.0.0.0 ./dashboard/run_dashboard_model_free.sh   # listen on all interfaces (public hosting)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PY:-/Users/dpuriz/Applications/miniconda3/envs/genai/bin/python}"
PORT="${PORT:-8501}"
HOST="${HOST:-localhost}"

export DASHBOARD_MODEL_FREE=1
# Public/model-free runs are password-gated by default.  Supply users through
# Streamlit secrets (see dashboard/README.md); set this to 0 only for a trusted
# local demo.
export DASHBOARD_REQUIRE_AUTH="${DASHBOARD_REQUIRE_AUTH:-1}"

exec "$PY" -m streamlit run "$HERE/app.py" \
    --server.port "$PORT" \
    --server.address "$HOST" \
    --server.headless true \
    --browser.gatherUsageStats false
