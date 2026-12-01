#!/usr/bin/env python
"""experiments/evaluate_mmd.py: the unbiased Gaussian-kernel MMD^2.

[1] matches a brute-force evaluation of the U-statistic formula
[2] unbiased: ~0 on average for two samples of ONE distribution (where the
    biased V-statistic is clearly positive), and clearly positive when only
    the DEPENDENCE between taxa differs -- same marginals, shuffled jointly
[3] the bandwidth depends on the real data alone (deterministic, model-free)
[4] every family: both draw types score to finite values through the shared
    draws, and the scorer and the renderers agree on the measure tag
"""
import sys

sys.path.insert(0, "src")
sys.path.insert(0, "experiments")

import numpy as np
import torch

import evaluate_cov_frobenius as ecf
import evaluate_mmd as emmd
import table_metrics as tm
from treevae.eval_metrics import rbf_mmd2
from treevae.dm import FlatDMVAE, TreeDMVAE
from treevae.model import FlatVAE, TreeRatioVAE
from treevae.pln import PLNTreeVAE, PLNVAE

fail = 0


def check(name, ok, detail=""):
    global fail
    print(f"[{'ok ' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        fail += 1


rng = np.random.default_rng(0)

# ── [1] ──────────────────────────────────────────────────────────────────────
X, Y, g = rng.normal(size=(7, 4)), rng.normal(1, 1, size=(9, 4)), 0.3
k = lambda a, b: np.exp(-g * ((a - b) ** 2).sum())
brute = (sum(k(X[i], X[j]) for i in range(7) for j in range(7) if i != j) / 42
         + sum(k(Y[i], Y[j]) for i in range(9) for j in range(9) if i != j) / 72
         - 2 * sum(k(x, y) for x in X for y in Y) / 63)
check("[1] U-statistic formula", np.isclose(emmd.mmd2_unbiased(X, Y, g), brute))

# ── [2] ──────────────────────────────────────────────────────────────────────
K = 30
# A CONTRAST factor (half the taxa up while the other half go down). A common
# factor would not do: closure to proportions cancels a shared shift exactly.
contrast = np.r_[np.ones(K // 2), -np.ones(K - K // 2)]


def comp(n):
    z = np.outer(rng.normal(0, 1.5, n), contrast) + rng.normal(0, 0.5, (n, K))
    p = np.exp(z - 1.5); return p / p.sum(1, keepdims=True)


ref = comp(400)
gam = emmd._median_gamma(ref)
same = [emmd.mmd2_unbiased(comp(60), comp(60), gam) for _ in range(200)]
biased = [rbf_mmd2(comp(60), comp(60), gamma=gam) for _ in range(50)]
se = np.std(same) / np.sqrt(len(same))
check("[2] unbiased under the null", abs(np.mean(same)) < 3 * se,
      f"(mean {np.mean(same):+.2e}, 3 SE {3 * se:.1e}; biased mean {np.mean(biased):+.2e})")
# Shuffle each taxon independently across rows: identical marginals, no
# dependence. Only the joint distribution differs.
A = comp(300)
B = np.column_stack([rng.permutation(comp(300)[:, j]) for j in range(K)])
B = B / B.sum(1, keepdims=True)
dep = emmd.mmd2_unbiased(A, B, gam)
null300 = [emmd.mmd2_unbiased(comp(300), comp(300), gam) for _ in range(20)]
check("[2] detects dependence alone", dep > 10 * np.std(null300),
      f"(MMD2 {dep:.2e} vs null sd {np.std(null300):.1e} at the same n)")

# ── [3]-[4] on toy models ───────────────────────────────────────────────────
Kt, NB, PER, DEPTH = 12, 3, 120, 2000
torch.manual_seed(0)
left, parent = torch.zeros(Kt - 1, Kt), torch.zeros(Kt - 1, Kt)
for i in range(Kt - 1):
    left[i, i] = 1.0
    parent[i, i:] = 1.0
TREE = dict(n_nodes=Kt - 1, left_mask=left, parent_mask=parent)
BASE = dict(K=Kt, n_batches=NB, latent_dim=4, hidden=16, n_layers=1,
            count_depth=DEPTH, zero_inflated=False,
            batch_taxon_present=(torch.rand(NB, Kt) > 0.2).float(),
            batch_taxon_prev=torch.rand(NB, Kt).clamp(0.05, 0.95))
props = torch.distributions.Dirichlet(torch.ones(Kt)).sample((NB * PER,))


class _DS:
    counts = torch.distributions.Multinomial(DEPTH, probs=props).sample()
    b_n = torch.arange(NB).repeat_interleave(PER)


bundle = {"dataset": _DS(), "n_batches": NB, "K": Kt}
batches = list(range(NB))
g1, g2 = emmd.bandwidths(bundle, batches), emmd.bandwidths(bundle, batches)
check("[3] bandwidth deterministic, from real data only",
      g1 == g2 and all(np.isfinite(v) and v > 0 for v in g1.values()), f"{g1}")

for fam, make in {"ltn": lambda: TreeRatioVAE(**TREE, **BASE),
                  "ln": lambda: FlatVAE(**BASE),
                  "dtm": lambda: TreeDMVAE(**TREE, **BASE),
                  "dm": lambda: FlatDMVAE(**BASE),
                  "pln": lambda: PLNVAE(**BASE),
                  "plntree": lambda: PLNTreeVAE(**TREE, **BASE)}.items():
    torch.manual_seed(1)
    model = make().eval()
    r = np.random.default_rng(1)
    terms = [emmd.batch_terms(real, rep.reshape(-1, Kt), g1, 100, r)
             for _, real, rep in ecf.posterior_draws(model, bundle, batches, 3, 100)]
    terms += [emmd.batch_terms(real, gen, g1, 100, r)
              for _, real, gen in ecf.prior_draws(model, bundle, batches, 150)]
    ok = len(terms) == 2 * NB and all(np.isfinite(t[f"mmd2_{sp}"])
                                      for t in terms for sp in emmd.SPACES)
    check(f"[4] {fam}: posterior and prior draws score", ok)

check("[4] measure tag shared with the renderers", emmd.MMD_MEASURE == tm.MMD_MEASURE)

print("FAILED" if fail else "all passed", f"({fail} failures)")
sys.exit(1 if fail else 0)
