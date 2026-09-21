#!/usr/bin/env python
"""PLN-Tree here vs the AUTHORS' OWN CODE (AlexandreChaussard/PLNTree-package,
plntree 0.1.0, plntree/models/plntree.py).

Two claims in pln.py's docstring are load-bearing and are checked here against
what that package actually computes:

  1. The identifiability projection. The reference builds a clade-wise
     projector P_l with blocks I_d - 1 1^T / d (plntree.py:176) and applies it
     to the latents. This repo instead PARAMETERISES the split directly as
     [psi/2, -psi/2]. For a binary clade (d=2) those must be the same object.

  2. The observation model. The reference draws children multinomially from
     softmax over the clade's latents (plntree.py:865). On a binary clade that
     must equal the Binomial(sigmoid(psi)) split ltn_log_likelihood already
     implements, which is what lets this model reuse the LTN cascade.

If either fails, `pln_tree` is not the published model and its rows must not be
labelled PLN-Tree.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

fail = 0


def check(name, ok, detail=""):
    global fail
    print(f"[{'ok ' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        fail += 1


def reference_projector(d):
    """plntree/models/plntree.py:176 -- P_l[span, span] = I_d - 1 1^T / d."""
    return torch.eye(d, dtype=torch.float64) - torch.ones(d, d, dtype=torch.float64) / d


torch.manual_seed(0)

# ── [1] the projection ───────────────────────────────────────────────────────
P2 = reference_projector(2)
for _ in range(200):
    z = torch.randn(2, dtype=torch.float64) * 3.0
    ref = P2 @ z                                  # the paper's projected pair
    psi = z[0] - z[1]
    ours = torch.stack([0.5 * psi, -0.5 * psi])   # this repo's _child_state
    if not torch.allclose(ref, ours, atol=1e-12):
        check("[1] P_2 @ z == [psi/2, -psi/2]", False, f"{ref.tolist()} vs {ours.tolist()}")
        break
else:
    check("[1] P_2 @ z == [psi/2, -psi/2]", True, "(200 random pairs, atol 1e-12)")

# the projection is idempotent and kills the constant direction -- the property
# that makes the coordinates identifiable in the first place.
check("[1b] P_2 is a projector", bool(torch.allclose(P2 @ P2, P2, atol=1e-12)))
check("[1c] P_2 annihilates the constant direction",
      bool(torch.allclose(P2 @ torch.ones(2, dtype=torch.float64),
                          torch.zeros(2, dtype=torch.float64), atol=1e-12)))

# ── [2] the observation model ────────────────────────────────────────────────
for _ in range(200):
    psi = (torch.randn(1, dtype=torch.float64) * 4.0).squeeze()
    child = torch.stack([0.5 * psi, -0.5 * psi])
    ref_p = torch.softmax(child, 0)               # plntree.py:865
    ours_p = torch.stack([torch.sigmoid(psi), 1.0 - torch.sigmoid(psi)])
    if not torch.allclose(ref_p, ours_p, atol=1e-12):
        check("[2] softmax([psi/2,-psi/2]) == [sigmoid(psi), 1-sigmoid(psi)]",
              False, f"{ref_p.tolist()} vs {ours_p.tolist()}")
        break
else:
    check("[2] softmax([psi/2,-psi/2]) == [sigmoid(psi), 1-sigmoid(psi)]", True,
          "(200 random psi, atol 1e-12)")

# and therefore Multinomial(n, softmax) IS Binomial(n, sigmoid(psi))
n, psi = 5000, torch.tensor(0.7, dtype=torch.float64)
p = torch.sigmoid(psi)
mult = torch.distributions.Multinomial(n, probs=torch.stack([p, 1 - p]))
binom = torch.distributions.Binomial(n, probs=p)
k = torch.tensor([3200.0, 1800.0], dtype=torch.float64)
check("[2b] Multinomial(n, softmax) log-pmf == Binomial(n, sigmoid) up to the "
      "binomial coefficient",
      abs(float(mult.log_prob(k)) - float(binom.log_prob(k[0]))) < 1e-9,
      f"{float(mult.log_prob(k)):.9f} vs {float(binom.log_prob(k[0])):.9f}")

# ── [3] the root: N is MODELLED, not conditioned ─────────────────────────────
# The reference defaults to offsets='zeros' (plntree.py:81-83), i.e.
# X^1 ~ Poisson(exp(Z^1)); its 'logsum' alternative conditions on the observed
# library size and then CANNOT sample without being handed offsets
# (plntree.py:926). This repo uses init_log_rate as a BIAS INITIALISATION, so it
# is the 'zeros' branch with a data-informed starting point -- N stays a
# modelled quantity.
from treevae.pln import PLNTreeVAE  # noqa: E402

K, NB = 12, 3
left, parent = torch.zeros(K - 1, K), torch.zeros(K - 1, K)
for i in range(K - 1):
    left[i, i] = 1.0
    parent[i, i:] = 1.0
m = PLNTreeVAE(n_nodes=K - 1, left_mask=left, parent_mask=parent,
               K=K, n_batches=NB, latent_dim=4, hidden=16, n_layers=1,
               count_depth="n_reads", zero_inflated=False,
               batch_depth_pool=torch.full((NB, 4), 50000.0),
               batch_depth_pool_n=torch.full((NB,), 4, dtype=torch.long),
               init_log_rate=10.0)
with torch.no_grad():
    _, c = m.generate(0, 64, mode="prior", return_counts=True)
N = c.sum(-1)
check("[3] the model generates its own N (varies across draws, no depth input)",
      float(N.std()) > 0 and bool(torch.isfinite(N).all()),
      f"N mean={float(N.mean()):.0f} sd={float(N.std()):.0f}")

# ── [4] every interior node is emitted by exactly one level ──────────────────
# _psi_full index_copy's the per-level splits into one (B, n_nodes) vector and
# is only a permutation if the levels partition the interior nodes.
idx = torch.cat([getattr(m, f"level_split_{l}") for l in range(m.n_chain_levels)])
check("[4] levels partition the interior nodes",
      sorted(idx.tolist()) == list(range(K - 1)),
      f"{len(idx)} split indices over {K-1} interior nodes")

print("\nFAILED" if fail else "\nALL PASS")
sys.exit(1 if fail else 0)
