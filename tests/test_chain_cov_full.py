#!/usr/bin/env python
"""PLN-Tree's chain_cov="full" must stay numerically usable.

Regression for the 2026-09-08 divergence: _ChainGaussian clamped the Cholesky
DIAGONAL (through logvar) but left the strictly-lower entries unbounded. With
the diagonal at its floor and off-diagonals of merely 0.1, a 70-node level gave
cond(scale_tril) ~ 2e10 and log_prob = NaN; the NaN reached the parameters
through the backward pass and surfaced one step later as a NaN eps inside the
u->z conditioner. Five cells failed, one per cohort, on this arm alone -- and
on no other arm, because "diag" has no off-diagonals and "lowrank" goes through
LowRankMultivariateNormal, where cov = F F^T + diag keeps the diagonal as a
structural floor.
"""
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from treevae.pln import MIN_CHAIN_LOGVAR, _ChainGaussian  # noqa: E402

fail = 0


def check(name, ok, detail=""):
    global fail
    print(f"[{'ok ' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        fail += 1


torch.manual_seed(0)
#: realistic tree-level widths: combined4 K=150, combined10 K=140, so an
#: interior level reaches ~70 nodes and the root layers are wider still.
WIDTHS = (8, 24, 70, 139)

for n in WIDTHS:
    for mult in (1.0, 100.0, 10_000.0):
        g = _ChainGaussian(d_in=16, n_out=n, hidden=32, cov="full")
        with torch.no_grad():
            # drive the tril head far past anything training would reach, and
            # pin the diagonal at its clamped FLOOR -- the worst case, since a
            # KL term pushes variance down.
            g.tril.weight.normal_(0, 1).mul_(mult)
            g.tril.bias.normal_(0, 1).mul_(mult)
            g.logvar.bias.fill_(MIN_CHAIN_LOGVAR)
        d = g.dist(torch.randn(4, 16))
        s = d.rsample()
        lp = d.log_prob(s)
        cond = float(torch.linalg.cond(d.scale_tril[0]))
        finite = bool(torch.isfinite(s).all() and torch.isfinite(lp).all())
        check(f"[1] n={n:<4} tril x{mult:<8.0f} finite", finite)
        # float32 carries ~7 digits; keep the Cholesky solve well inside that.
        check(f"[2] n={n:<4} tril x{mult:<8.0f} well-conditioned", cond < 1e3,
              f"cond={cond:.3e}")

# [3] the bound must scale with n: |L_ij| <= d_i alone is NOT enough, because a
#     unit-lower-triangular matrix with entries near +-1 has an inverse growing
#     like 2^k. Demonstrate that the implementation does divide by sqrt(n).
g = _ChainGaussian(d_in=16, n_out=139, hidden=32, cov="full")
with torch.no_grad():
    g.tril.weight.normal_(0, 1).mul_(1e4)
    g.tril.bias.normal_(0, 1).mul_(1e4)
    g.logvar.bias.fill_(0.0)                 # diagonal = exp(0) = 1
L = g.dist(torch.randn(2, 16)).scale_tril[0]
off_max = float(L.tril(-1).abs().max())
check("[3] off-diagonals bounded by d/sqrt(n)",
      off_max <= 1.0 / math.sqrt(139) + 1e-5,
      f"max|off|={off_max:.4f} vs bound {1/math.sqrt(139):.4f}")

# [4] "full" still NESTS "diag": tril is zero-initialised, so a fresh model has
#     exactly zero off-diagonals and is the diagonal model at step 0.
fresh = _ChainGaussian(d_in=16, n_out=24, hidden=32, cov="full")
L0 = fresh.dist(torch.randn(4, 16)).scale_tril
check("[4] zero-init => exactly diagonal at step 0",
      float(L0.tril(-1).abs().max()) == 0.0)

# [5] gradients still flow to the tril head -- a bound that killed the gradient
#     would make the arm identical to diag forever.
g = _ChainGaussian(d_in=16, n_out=24, hidden=32, cov="full")
with torch.no_grad():
    g.tril.bias.normal_(0, 0.5)
d = g.dist(torch.randn(4, 16))
d.log_prob(d.rsample()).sum().backward()
gr = g.tril.bias.grad
check("[5] gradient reaches the tril head",
      gr is not None and bool(torch.isfinite(gr).all()) and float(gr.abs().max()) > 0,
      f"max|grad|={float(gr.abs().max()):.3e}")

print("\nFAILED" if fail else "\nALL PASS")
sys.exit(1 if fail else 0)
