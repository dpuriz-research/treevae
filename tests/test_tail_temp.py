#!/usr/bin/env python
"""Contract for treevae.tail_temp: identity at T=1, the paper formula
elsewhere, and agreement with the investigation script's own transform."""
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from treevae.tail_temp import is_off, tail_log_props, tail_props  # noqa: E402

fail = 0


def check(name, ok, detail=""):
    global fail
    print(f"[{'ok ' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        fail += 1


torch.manual_seed(0)
lp = torch.log_softmax(torch.randn(64, 120) * 3.0, dim=-1)

# [1] T=1 is EXACTLY the identity -- bit-identical, not merely close, so every
# pre-existing run is unaffected by this module's existence.
out = tail_log_props(lp, 1.0, 1e-3)
check("[1] T=1 is bit-identical", bool(torch.equal(out, lp)))
check("[1] is_off(1.0) and is_off(None)", is_off(1.0) and is_off(None))

# [2] output is a proper log-composition
for T, c in [(0.3, 1e-3), (0.5, 1e-2), (0.1, 1e-4), (2.0, 1e-3)]:
    o = tail_log_props(lp, T, c)
    tot = o.logsumexp(-1)
    check(f"[2] normalised T={T} c={c}", bool(torch.allclose(tot, torch.zeros_like(tot), atol=1e-5)),
          f"max|logsumexp|={tot.abs().max():.2e}")

# [3] matches the closed form w_k = c (p_k/c)^(1/T) below the cutoff, p_k above,
#     then renormalised -- computed independently in probability space.
T, c = 0.3, 1e-3
p = lp.exp().double()
w = torch.where(p < c, c * (p / c) ** (1.0 / T), p)
ref = w / w.sum(-1, keepdim=True)
got = tail_log_props(lp, T, c).exp().double()
check("[3] matches closed form", bool(torch.allclose(got, ref, atol=1e-9)),
      f"max abs diff={float((got - ref).abs().max()):.3e}")

# [4] agrees with experiments/ltn_temperature_investigation.py's own transform,
#     which is what the 2026-09-08 calibration numbers were produced with.
lc = math.log(c)
inv = torch.where(lp < lc, lc + (lp - lc) / T, lp)
inv = torch.softmax(inv, -1)
check("[4] agrees with investigation transform",
      bool(torch.allclose(tail_log_props(lp, T, c).exp(), inv, atol=1e-6)),
      f"max abs diff={float((tail_log_props(lp, T, c).exp() - inv).abs().max()):.3e}")

# [5] T<1 suppresses the tail RELATIVE to the head. Renormalisation makes the
#     naive "every sub-cutoff entry shrinks" claim false -- the normaliser is
#     < 1, so a taxon just below the cutoff can still rise in absolute terms.
#     The renormalisation-invariant statement is that the tail-to-head mass
#     ratio strictly falls, which is what the control is actually for.
below = lp.exp() < c
p0 = lp.exp().double()
p1 = tail_log_props(lp, 0.3, c).exp().double()
r0 = (p0 * below).sum(-1) / (p0 * ~below).sum(-1)
r1 = (p1 * below).sum(-1) / (p1 * ~below).sum(-1)
check("[5] T<1 lowers tail:head mass ratio", bool((r1 < r0).all()),
      f"median ratio {float((r1 / r0).median()):.4f} of baseline")

# [5b] and the head keeps its internal ratios exactly -- the property that
#      separates this from a global (leaf/node) temperature.
head_ratio_0 = p0[0][~below[0]][:-1] / p0[0][~below[0]][1:]
head_ratio_1 = p1[0][~below[0]][:-1] / p1[0][~below[0]][1:]
check("[5b] head ratios preserved",
      bool(torch.allclose(head_ratio_0, head_ratio_1, rtol=1e-6)),
      f"max rel diff={float(((head_ratio_1 - head_ratio_0) / head_ratio_0).abs().max()):.2e}")

# [6] tail_props agrees with tail_log_props on the same input
check("[6] tail_props == tail_log_props",
      bool(torch.allclose(tail_props(lp.exp(), T, c), tail_log_props(lp, T, c).exp(), atol=1e-6)))

# [7] bad settings are rejected rather than silently accepted
for bad_T, bad_c in [(-1.0, 1e-3), (-1e-9, 1e-3)]:
    try:
        tail_log_props(lp, bad_T, bad_c); ok = False
    except ValueError:
        ok = True
    check(f"[7] rejects T={bad_T}", ok)
for bad_c in [0.0, 1.0, 2.0]:
    try:
        tail_log_props(lp, 0.3, bad_c); ok = False
    except ValueError:
        ok = True
    check(f"[7] rejects c={bad_c}", ok)

# [8] T=0 is a hard detection threshold: below c -> exactly 0, ratios above c
# kept, rows renormalised, and it is the T -> 0 limit of the soft transform.
c = 1e-3
p = lp.exp()
h = tail_log_props(lp, 0.0, c).exp()
keep = p >= c
check("[8] T=0 zeroes every p < c", bool((h[~keep] == 0).all()))
check("[8] T=0 rows sum to 1", bool(torch.allclose(h.sum(-1), torch.ones(len(h)), atol=1e-5)))
ratio = (h / p)[keep]
rows = keep.nonzero()[:, 0]
same = all(torch.allclose(ratio[rows == r], ratio[rows == r][0].expand_as(ratio[rows == r]), rtol=1e-4)
           for r in rows.unique())
check("[8] T=0 keeps the ratios among p >= c", same)
check("[8] T=0 is the T->0 limit", bool(torch.allclose(tail_log_props(lp, 1e-4, c).exp(), h, atol=1e-6)))
low = torch.log(torch.tensor([[0.2, 0.5, 0.3]]))      # every entry < c = 0.6
got = tail_log_props(low, 0.0, 0.6).exp()
check("[8] T=0 keeps a row's largest entry when nothing reaches c",
      bool(torch.allclose(got, torch.tensor([[0.0, 1.0, 0.0]]))))
check("[8] T=0 is not 'off'", not is_off(0.0))

print("\nFAILED" if fail else "\nALL PASS")
sys.exit(1 if fail else 0)
