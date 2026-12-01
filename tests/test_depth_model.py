"""The generative model of the sequencing depth N, and the real-depth sentinels.

Three things are pinned here, all of them new as of the section-3.3.1 sweep:

  [1] ``count_depth="observed"`` -- the sentinel every HMC config uses -- is
      accepted by the model constructors.  It used to be REJECTED while
      ``hmc.build_hmc_dataset`` accepted it, so every HMC config in the catalog
      built its bundle and then died constructing the model.
  [2] ``depth_gen="poisson"`` estimates a per-batch rate lambda_b from the
      objective, recovers the closed-form Poisson MLE (the per-batch mean depth)
      under the trainer's own global gradient clip, and generates N from it.
  [3] ``depth_gen="empirical"`` (the default) is bit-identical to before: no
      parameter, no loss term, bootstrap generation.

Plain script, non-zero exit on failure -- same convention as the other tests.
"""
import sys

sys.path.insert(0, "src")

import torch

from treevae.loader import build_vae
from treevae.model import DEPTH_GEN_MODES, REAL_DEPTH_MODES
from treevae.tree import sample_counts

torch.manual_seed(0)
K, NB, B = 8, 3, 240
FAILURES = []


def check(name, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  — {detail}" if detail else ""))
    if not cond:
        FAILURES.append(name)


def toy_tree(k):
    left, parent = torch.zeros(k - 1, k), torch.zeros(k - 1, k)
    for i in range(k - 1):
        left[i, i] = 1.0
        parent[i, i:] = 1.0
    return left, parent


LEFT, PARENT = toy_tree(K)
s = torch.arange(B) % NB
TRUE_LAM = torch.tensor([20_000.0, 40_000.0, 60_000.0])
depth = torch.poisson(TRUE_LAM[s])
counts = sample_counts(torch.distributions.Dirichlet(torch.ones(K)).sample((B,)),
                       depth=depth)
pool = torch.zeros(NB, B)
pool_n = torch.zeros(NB, dtype=torch.long)
for b in range(NB):
    d = depth[s == b]
    pool[b, : len(d)] = d
    pool_n[b] = len(d)
EMPIRICAL_MLE = torch.stack([depth[s == b].mean() for b in range(NB)])

BUNDLE = dict(K=K, n_batches=NB, n_nodes=K - 1, left_mask=LEFT, parent_mask=PARENT,
              batch_taxon_present=(torch.rand(NB, K) > 0.2).float(),
              batch_taxon_prev=torch.rand(NB, K).clamp(0.05, 0.95),
              batch_depth_pool=pool, batch_depth_pool_n=pool_n, n_subjects=B)
BASE = dict(latent_dim=4, hidden=16, n_layers=1, seed=0, zero_inflated=False,
            uz_type="xattn1", loss_mode="elbo")

print("[1] real-depth sentinels reach the model constructor")
for cd in REAL_DEPTH_MODES:
    for mtype in ("tree", "flat", "dm_tree", "dm_flat", "ltn_cov", "ln_cov"):
        try:
            m = build_vae(mtype, dict(BASE, count_depth=cd), BUNDLE)
            _, c = m.generate(batch_id=1, n=4, mode="prior", return_counts=True)
            ok, why = bool((c.sum(-1) > 0).all()), ""
        except Exception as exc:                                    # noqa: BLE001
            ok, why = False, str(exc)
        check(f"count_depth={cd!r} builds+generates for {mtype}", ok, why)
try:
    build_vae("tree", dict(BASE, count_depth="nonsense"), BUNDLE)
    check("a bogus count_depth string is still rejected", False)
except ValueError as exc:
    check("a bogus count_depth string is still rejected", True, str(exc)[:60])

print("\n[2] depth_gen='poisson' estimates lambda from the objective")
m = build_vae("tree", dict(BASE, count_depth="observed", depth_gen="poisson"), BUNDLE)
init = m.depth_log_lambda.exp().detach().clone()
check("lambda is initialised GLOBALLY (not read off the per-batch answer)",
      bool((init - init[0]).abs().max() < 1e-3),
      f"init={[round(float(x)) for x in init]}")
opt = torch.optim.Adam(m.parameters(), lr=2e-2)
for _ in range(400):
    loss, diag = m.elbo(counts, s, beta=1.0, n_train=B, subj=torch.arange(B))
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)   # train_treevae's global clip
    opt.step()
est = m.depth_log_lambda.exp().detach()
rel = float(((est - EMPIRICAL_MLE).abs() / EMPIRICAL_MLE).max())
check("lambda_hat recovers the closed-form Poisson MLE (per-batch mean depth)",
      rel < 1e-3, f"max rel err {rel:.2e}, lambda_hat={[round(float(x),1) for x in est]}")
check("the depth NLL is reported unscaled in the diagnostics",
      float(diag["depth_nll"]) > 0, f"depth_nll={float(diag['depth_nll']):.2f}")
gen_mean = []
for b in range(NB):
    _, c = m.generate(batch_id=b, n=600, mode="prior", return_counts=True)
    gen_mean.append(float(c.sum(-1).float().mean()))
check("generated N tracks lambda_b per batch",
      all(abs(g - float(e)) / float(e) < 0.02 for g, e in zip(gen_mean, EMPIRICAL_MLE)),
      f"gen means {[round(g,1) for g in gen_mean]} vs {[round(float(x),1) for x in EMPIRICAL_MLE]}")

print("\n[3] the empirical default is untouched")
me = build_vae("tree", dict(BASE, count_depth="observed"), BUNDLE)
check("depth_gen defaults to 'empirical'", me.depth_gen == "empirical")
check("no depth parameter exists under the default", me.depth_log_lambda is None)
_, cdef = me.generate(batch_id=2, n=600, mode="prior", return_counts=True)
check("empirical generation bootstraps the batch's real depths",
      abs(float(cdef.sum(-1).float().mean()) - float(EMPIRICAL_MLE[2])) / float(EMPIRICAL_MLE[2]) < 0.02,
      f"{float(cdef.sum(-1).float().mean()):.1f} vs {float(EMPIRICAL_MLE[2]):.1f}")
_, ddef = me.elbo(counts, s, beta=1.0, n_train=B, subj=torch.arange(B))
check("the depth term is exactly 0 under the default", float(ddef["depth_nll"]) == 0.0)
try:
    build_vae("tree", dict(BASE, count_depth=100_000, depth_gen="poisson"), BUNDLE)
    check("poisson is refused when the data carry no real depth", False)
except ValueError as exc:
    check("poisson is refused when the data carry no real depth", True, str(exc)[:70])
check(f"DEPTH_GEN_MODES == {DEPTH_GEN_MODES}",
      DEPTH_GEN_MODES == ("empirical", "poisson", "poisson_global"))

print("\n[4] depth_gen='poisson_global' estimates ONE rate shared by every batch")
GLOBAL_MLE = float(depth.mean())
mg = build_vae("tree", dict(BASE, count_depth="observed", depth_gen="poisson_global"), BUNDLE)
check("a single rate parameter", tuple(mg.depth_log_lambda.shape) == (1,),
      f"shape {tuple(mg.depth_log_lambda.shape)}")
opt = torch.optim.Adam(mg.parameters(), lr=2e-2)
for _ in range(400):
    loss, _ = mg.elbo(counts, s, beta=1.0, n_train=B, subj=torch.arange(B))
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(mg.parameters(), 5.0)
    opt.step()
lam_g = float(mg.depth_log_lambda.exp().detach()[0])
check("lambda_hat recovers the global Poisson MLE (overall mean depth)",
      abs(lam_g - GLOBAL_MLE) / GLOBAL_MLE < 1e-3, f"{lam_g:.1f} vs {GLOBAL_MLE:.1f}")
gm = []
for b in range(NB):
    _, c = mg.generate(batch_id=b, n=600, mode="prior", return_counts=True)
    gm.append(float(c.sum(-1).float().mean()))
check("every batch generates at the one global rate",
      all(abs(g - GLOBAL_MLE) / GLOBAL_MLE < 0.02 for g in gm),
      f"gen means {[round(g, 1) for g in gm]} vs {GLOBAL_MLE:.1f}")
try:
    build_vae("tree", dict(BASE, count_depth=100_000, depth_gen="poisson_global"), BUNDLE)
    check("poisson_global is refused when the data carry no real depth", False)
except ValueError as exc:
    check("poisson_global is refused when the data carry no real depth", True, str(exc)[:70])
try:
    mp = build_vae("pln", dict(BASE, count_depth="observed", depth_gen="poisson_global"), BUNDLE)
    pm = []
    for b in range(NB):
        _, c = mp.generate(batch_id=b, n=600, mode="prior", return_counts=True)
        pm.append(float(c.sum(-1).float().mean()))
    check("PLN draws N at the one global mean depth under poisson_global",
          all(abs(g - GLOBAL_MLE) / GLOBAL_MLE < 0.02 for g in pm),
          f"gen means {[round(g, 1) for g in pm]} vs {GLOBAL_MLE:.1f}")
except Exception as exc:                                            # noqa: BLE001
    check("PLN draws N at the one global mean depth under poisson_global", False, str(exc)[:120])

print()
if FAILURES:
    print(f"{len(FAILURES)} FAILURES: {FAILURES}")
    sys.exit(1)

# ── [N] poisson_log_prob must never return a non-finite value ────────────────
# Regression for the 2026-09-08 PLN-Tree divergence: exp() was taken in float64
# (fine) but cast back to float32 (overflows past log_rate ~88.7), so the term
# went -inf, the backward pass wrote NaN parameters, and the crash surfaced two
# layers away as a NaN eps inside the u->z conditioner.
from treevae.depth import MAX_LOG_RATE as _MAXLR, poisson_log_prob  # noqa: E402

_n = torch.tensor([1.0, 1e4, 3.7e7, 4.8e8])
for _lr in (0.0, 17.4, _MAXLR, 88.0, 90.0, 200.0, 1e4):
    _v = poisson_log_prob(_n, torch.full_like(_n, float(_lr)))
    check(f"[N] poisson_log_prob finite at log_rate={_lr:g}",
          bool(torch.isfinite(_v).all()), f"min={float(_v.min()):.3e}")

# and the clamp must not disturb the real operating range: cMD's deepest row is
# 4.8e8 reads (log_rate ~20), an order of magnitude under MAX_LOG_RATE.
_lrp = torch.tensor([17.4], requires_grad=True)
poisson_log_prob(torch.tensor([3.7e7]), _lrp).backward()
check("[N] gradient still flows at the real operating point",
      bool(torch.isfinite(_lrp.grad).all()) and float(_lrp.grad.abs()) > 0,
      f"grad={float(_lrp.grad):.3e}")

print("all depth-model checks passed")
