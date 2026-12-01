"""Recompute every quoted percentage/ratio from Table 9's source (sec331_likelihood.tex)."""
import re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
t = (ROOT / "thesis_assets/holdout/sec331_likelihood.tex").read_text()
blocks = re.split(r"\\textit\{", t)          # metric blocks: Bray--Curtis, Richness, Raw covariance
def rows(block):
    out = {}
    for line in block.split("\n"):
        m = re.match(r"\s*(DM|DTM|LN|LTN|PLN|PLN--Tree)\s*&(.*)\\\\", line)
        if m:
            cells = [re.findall(r"(\d+\.\d+)", c) for c in m.group(2).split("&")]
            out[m.group(1)] = cells          # per cohort: [prior, prior_ci, post, post_ci]
    return out
bc = rows([b for b in blocks if b.startswith("Bray")][0])
cov = rows([b for b in blocks if b.startswith("Raw cov")][0])
H = 3  # cohort columns: cMD-4, cMD-10, Disease, Healthy, HMC
pr = lambda d, m: float(d[m][H][0]); po = lambda d, m: float(d[m][H][2])
checks = [
    ("DM->DTM prior BC improvement 43.0%", 100 * (1 - pr(bc, "DTM") / pr(bc, "DM")), 43.0),
    ("LN->LTN prior BC improvement 34.6%", 100 * (1 - pr(bc, "LTN") / pr(bc, "LN")), 34.6),
    ("PLN->PLN-Tree prior BC improvement 87.0%", 100 * (1 - pr(bc, "PLN--Tree") / pr(bc, "PLN")), 87.0),
    ("LTN/DTM prior BC ratio 3.80", pr(bc, "LTN") / pr(bc, "DTM"), 3.80),
    ("LTN vs DTM posterior BC improvement 81.8%", 100 * (1 - po(bc, "LTN") / po(bc, "DTM")), 81.8),
    ("LTN vs DTM posterior covariance improvement 64.1%", 100 * (1 - po(cov, "LTN") / po(cov, "DTM")), 64.1),
]
bad = 0
for name, got, want in checks:
    ok = abs(got - want) < 0.051 * (1 if want > 10 else 0.2)
    bad += not ok
    print(f"{'OK ' if ok else 'BAD'} {name}: recomputed {got:.2f}")
raise SystemExit(bad)
