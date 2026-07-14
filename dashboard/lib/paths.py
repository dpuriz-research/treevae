"""Project paths + sys.path wiring so the dashboard can import ``treevae``."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# dashboard/lib/paths.py -> project root is two levels up.
ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# Data locations (see CLAUDE.md).
CMD_DIR = ROOT / "curatedMetagenomicData_output"
HMC_DIR = ROOT / "hmc_data"
ASSETS_DIR = ROOT / "assets"
OUTPUTS_DIR = ROOT / "outputs"
METAPHLAN_TREE = ASSETS_DIR / "metaphlan3_tree.nwk"

# Public-mode hardening (see dashboard/run_dashboard_model_free.sh): every
# checkpoint/training-curve/eval-image/job lookup in lib/models.py, lib/runs.py
# and lib/jobs.py resolves through OUTPUTS_DIR, and each already no-ops on a
# missing directory. Pointing it at a path that can never exist means those
# trained-model artifacts stay unreadable at the filesystem level even if a
# future code change reintroduces a UI path to them — not just hidden in
# app.py — which matters once this build is reachable over the network.
# streamlit-cloud-deploy branch: default to blocked (see app.py's matching
# default flip) so this is safe even without DASHBOARD_MODEL_FREE set.
if os.environ.get("DASHBOARD_MODEL_FREE", "1") == "1":
    OUTPUTS_DIR = ROOT / ".model_free_blocked_outputs"
