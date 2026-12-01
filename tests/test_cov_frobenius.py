#!/usr/bin/env python
"""experiments/evaluate_cov_frobenius.py: the statistic, its noise floor, and
the claim that its posterior phase replays measure 1's draws exactly.

[1] identical inputs give exactly 0; the norm ignores the diagonal and only
    the diagonal; the scorer and the table code agree on the measure tag
[2] the perfect-generator floor predicts the plug-in off-diagonal distance
    between two independent samples of ONE sparse compositional distribution
[3] every family: the posterior phase sees the same real rows and decodes the
    same reconstructions as evaluate_paper_metrics.ground_truth_eval -- with
    batches large enough to hit BOTH numpy draws measure 1 makes per batch
    (the cap subsample and the h^2 subsample), so the stream alignment is
    actually exercised
[4] prior phase: max(N_b, gen_floor) draws, finite terms, and a floor that
    depends on the real data alone (identical across models)
[5] the summary is an equal-weight mean over batches
"""
import sys

sys.path.insert(0, "src")
sys.path.insert(0, "experiments")

import numpy as np
import torch

import evaluate_cov_frobenius as ecf
import evaluate_paper_metrics as epm
import table_metrics as tm
from treevae.dm import FlatDMVAE, TreeDMVAE
from treevae.ltn_cov import LNCovVAE, LTNCovVAE
from treevae.model import FlatVAE, TreeRatioVAE
from treevae.pln import PLNTreeVAE, PLNVAE

epm.SKIP_H2 = True
fail = 0


def check(name, ok, detail=""):
    global fail
    print(f"[{'ok ' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        fail += 1


# ── [1] ──────────────────────────────────────────────────────────────────────
rng = np.random.default_rng(0)
X = rng.dirichlet(np.ones(20), 50)
t = ecf.cov_terms(X, X, floor=True)
check("[1] identical samples", t["offdiag"] == 0.0 and t["offdiag_rel"] == 0.0
      and t["offdiag_floor"] > 0)
A = rng.normal(size=(6, 6))
off = A - np.diag(np.diag(A))
check("[1] off-diagonal norm", ecf.offdiag_fro(np.diag(rng.normal(size=6))) == 0.0
      and np.isclose(ecf.offdiag_fro(A), np.sqrt((off ** 2).sum()))
      and np.isclose(ecf.offdiag_fro(A + np.diag(rng.normal(size=6))),
                     ecf.offdiag_fro(A)))
check("[1] measure tag shared with the renderers", ecf.COV_MEASURE == tm.COV_MEASURE,
      f"({ecf.COV_MEASURE!r} vs {tm.COV_MEASURE!r})")

# A heterogeneous pair of real covariance norms distinguishes the prose's
# ratio of sums from both the raw error and a mean of per-study ratios.
normalized = ecf.summarise([
    dict(mode="prior", offdiag=1., offdiag_rel=1., real_offdiag_norm=1., offdiag_floor=.1),
    dict(mode="prior", offdiag=3., offdiag_rel=1./3., real_offdiag_norm=9., offdiag_floor=.3),
    dict(mode="posterior", offdiag=.5, offdiag_rel=.25, real_offdiag_norm=2.),
])
check("[1] normalized F uses the ratio of sums within a seed",
      np.isclose(normalized["gen_cov_offdiag_normalized"], .4)
      and np.isclose(normalized["gen_cov_offdiag_floor_normalized"], .04)
      and np.isclose(normalized["gt_cov_offdiag_normalized"], .25)
      and not np.isclose(normalized["gen_cov_offdiag_normalized"],
                         normalized["gen_cov_offdiag_rel"]))
check("[1] table F and its reference use normalized fields",
      tm.COV.a.gen == "gen_cov_offdiag_normalized"
      and tm.COV.a.floor == "gen_cov_offdiag_floor_normalized")

# ── [2] ──────────────────────────────────────────────────────────────────────
K2 = 60
mu, prev = rng.normal(-5, 2, K2), rng.uniform(0.2, 0.95, K2)


def population(n):
    a = np.exp(mu + rng.normal(0, 1.5, (n, K2))) * (rng.random((n, K2)) < prev)
    a[a.sum(1) == 0, 0] = 1.0
    x = np.stack([rng.multinomial(50_000, r / r.sum()) for r in a])
    return x / x.sum(1, keepdims=True)


for n, m in ((60, 200), (300, 300)):
    d, f = [], []
    for _ in range(40):
        t = ecf.cov_terms(population(n), population(m), floor=True)
        d.append(t["offdiag"]); f.append(t["offdiag_floor"])
    ratio = np.mean(f) / np.mean(d)
    check(f"[2] floor vs same-distribution plug-in, N={n} M={m}",
          0.85 < ratio < 1.15, f"(ratio {ratio:.3f})")

# ── [3]-[5] on every family ──────────────────────────────────────────────────
K, NB, PER, DEPTH = 12, 3, 200, 2000
torch.manual_seed(0)


def toy_tree(k):
    left, parent = torch.zeros(k - 1, k), torch.zeros(k - 1, k)
    for i in range(k - 1):
        left[i, i] = 1.0
        parent[i, i:] = 1.0
    return left, parent


LEFT, PARENT = toy_tree(K)
TREE = dict(n_nodes=K - 1, left_mask=LEFT, parent_mask=PARENT)
BASE = dict(K=K, n_batches=NB, latent_dim=4, hidden=16, n_layers=1,
            count_depth=DEPTH, zero_inflated=False,
            batch_taxon_present=(torch.rand(NB, K) > 0.2).float(),
            batch_taxon_prev=torch.rand(NB, K).clamp(0.05, 0.95))
props = torch.distributions.Dirichlet(torch.ones(K)).sample((NB * PER,))


class _DS:
    counts = torch.distributions.Multinomial(DEPTH, probs=props).sample()
    b_n = torch.arange(NB).repeat_interleave(PER)


bundle = {"dataset": _DS(), "n_batches": NB, "K": K}
batches = list(range(NB))
# cap 160 < PER keeps the cap draw live; 160 > RDR_CAP_PER_BATCH keeps the h^2
# subsample draw live too -- both must be consumed in measure 1's order.
CAP, M, GEN_FLOOR = 160, 3, 250
assert CAP > epm.RDR_CAP_PER_BATCH

FAMILIES = {
    "ltn": lambda: TreeRatioVAE(**TREE, **BASE),
    "ln": lambda: FlatVAE(**BASE),
    "dtm": lambda: TreeDMVAE(**TREE, **BASE),
    "dm": lambda: FlatDMVAE(**BASE),
    "ltn_cov": lambda: LTNCovVAE(**TREE, **BASE),
    "ln_cov": lambda: LNCovVAE(**BASE),
    "pln": lambda: PLNVAE(**BASE),
    "plntree": lambda: PLNTreeVAE(**TREE, **BASE),
}

floors = {}
for fam, make in FAMILIES.items():
    torch.manual_seed(1)
    model = make().eval()
    seen = {"epm": [], "ecf": []}
    orig = model.reconstruct_predictive

    def spy(key):
        def f(*a, **k):
            out = orig(*a, **k)
            seen[key].append((a[0].clone(), out.clone()))
            return out
        return f

    torch.manual_seed(epm.RNG_SEED)                # exactly score_run()
    model.reconstruct_predictive = spy("epm")
    epm.ground_truth_eval(model, bundle, batches, M, CAP,
                          np.random.default_rng(epm.RNG_SEED))
    model.reconstruct_predictive = spy("ecf")
    post = ecf.posterior_terms(model, bundle, batches, M, CAP)
    model.reconstruct_predictive = orig
    same = (len(seen["epm"]) == len(seen["ecf"]) == NB and all(
        torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
        for a, b in zip(seen["epm"], seen["ecf"])))
    check(f"[3] {fam}: replays measure 1's rows and reconstructions", same)

    prior = ecf.prior_terms(model, bundle, batches, GEN_FLOOR)
    rows = post + prior
    sizes_ok = (all(r["n_real"] == CAP and r["n_gen"] == CAP * M for r in post)
                and all(r["n_real"] == PER and r["n_gen"] == max(PER, GEN_FLOOR)
                        for r in prior))
    finite = all(np.isfinite(v) for r in rows for k, v in r.items()
                 if k.startswith("offdiag"))
    check(f"[4] {fam}: draw counts and finite terms", sizes_ok and finite)
    floors[fam] = [r["offdiag_floor"] for r in prior]

    summ = ecf.summarise(rows)
    eq = (np.isclose(summ["gen_cov_offdiag"], np.mean([r["offdiag"] for r in prior]))
          and np.isclose(summ["gt_cov_offdiag_rel"],
                         np.mean([r["offdiag_rel"] for r in post]))
          and "gt_cov_offdiag_floor" not in summ)
    check(f"[5] {fam}: equal-weight batch mean", eq)

check("[4] floor is model-independent",
      all(v == floors["ltn"] for v in floors.values()))

# ── [6] the renderers' score lookup ─────────────────────────────────────────
# A stale local metrics_cov.json (an earlier measure) must fall through to a
# current row in DSI's collect CSV, a current local JSON must win, and stale
# data alone must attach nothing.
import json
import tempfile
from pathlib import Path

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    run = root / "outputs" / "root" / "cohort" / "run"
    run.mkdir(parents=True)
    paper = run / "metrics_paper.json"
    prov = {"eval_seed": 0, "m_draws": 30, "cap_per_batch": 500,
            "tail_temp": 1.0, "tail_cutoff": 0.001}
    paper.write_text(json.dumps(prov))
    current = {**prov, "cov_measure": tm.COV_MEASURE, "gen_cov_offdiag": 2.0}
    saved = (tm.ROOT, tm.collected)
    tm.ROOT = root
    try:
        (run / "metrics_cov.json").write_text(json.dumps({**prov, "gen_cov_frob": 9.0}))
        tm.collected = lambda src, sfx: ({"outputs/root/cohort/run": current}
                                         if src.stem == "metrics_cov" else {})
        row = tm.with_cov(dict(prov), paper)
        check("[6] stale local JSON falls through to the collect CSV",
              row.get("gen_cov_offdiag") == 2.0 and "gen_cov_frob" not in row)
        (run / "metrics_cov.json").write_text(json.dumps({**current, "gen_cov_offdiag": 1.0}))
        check("[6] a current local JSON wins",
              tm.with_cov(dict(prov), paper).get("gen_cov_offdiag") == 1.0)
        (run / "metrics_cov.json").write_text(json.dumps({**prov, "gen_cov_frob": 9.0}))
        tm.collected = lambda src, sfx: {}
        before = tm.stale()
        row = tm.with_cov(dict(prov), paper)
        check("[6] stale data alone attaches nothing",
              not any(k.startswith("gen_cov") for k in row) and tm.stale() == before + 1)
    finally:
        tm.ROOT, tm.collected = saved

print("FAILED" if fail else "all passed", f"({fail} failures)")
sys.exit(1 if fail else 0)
