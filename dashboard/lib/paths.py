"""Project paths + sys.path wiring so the dashboard can import ``treevae``."""

from __future__ import annotations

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
