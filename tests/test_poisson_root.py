#!/usr/bin/env python
"""The two Poisson root-count mechanisms reach every family that conditions on N.

Guards a SILENT failure: until 2026-09-08 `loader.model_extras` did not forward
`poisson_depth` for dm_tree/dm_flat, so a config setting it was accepted and
ignored -- a plain DM trained under a name claiming a Poisson root. The
constructors accepted the kwarg all along, which is exactly why nothing raised.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import torch  # noqa: E402

import preflight_sec331 as pf  # noqa: E402
from treevae.loader import build_vae  # noqa: E402

FAMILIES = ("tree", "flat", "dm_tree", "dm_flat")
BASE = dict(latent_dim=4, hidden=16, n_layers=1, count_depth="n_reads",
            zero_inflated=False, uz_type="mhattn", loss_mode="elbo")

bundle = pf.synthetic_bundle(K=12, n_batches=3, n_rows=96)
counts, s = bundle["dataset"].counts, bundle["dataset"].b_n
fail = 0


def check(name, ok, detail=""):
    global fail
    print(f"[{'ok ' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        fail += 1


for mt in FAMILIES:
    base = build_vae(mt, dict(BASE, model=mt), bundle)
    pd_ = build_vae(mt, dict(BASE, model=mt, poisson_depth=True), bundle)
    dg = build_vae(mt, dict(BASE, model=mt, depth_gen="poisson"), bundle)

    # [1] poisson_depth actually BUILDS the total head -- the bug was that this
    #     silently stayed False for the two conjugate families.
    check(f"[1] {mt}: poisson_depth builds total",
          getattr(pd_, "total", None) is not None)
    check(f"[1] {mt}: baseline has no total",
          getattr(base, "total", None) is None)

    # [2] it adds PARAMETERS, so the two are not the same model wearing two names
    n_base = sum(p.numel() for p in base.parameters())
    n_pd = sum(p.numel() for p in pd_.parameters())
    check(f"[2] {mt}: poisson_depth adds parameters", n_pd > n_base,
          f"{n_base:,} -> {n_pd:,}")

    # [3] depth_gen='poisson' is the OTHER mechanism: a per-batch rate, no
    #     total head. The two must be distinguishable, not aliases.
    check(f"[3] {mt}: depth_gen=poisson sets the mode",
          dg.depth_gen == "poisson" and getattr(dg, "total", None) is None)
    check(f"[3] {mt}: poisson_depth leaves depth_gen alone",
          pd_.depth_gen == "empirical")

    # [4] the objective actually MOVES -- a head nothing reads would satisfy
    #     [1]-[3] and still be inert.
    torch.manual_seed(0)
    l_base = base.elbo(counts, s)
    torch.manual_seed(0)
    l_pd = pd_.elbo(counts, s)
    torch.manual_seed(0)
    l_dg = dg.elbo(counts, s)
    f = lambda v: float(v[0] if isinstance(v, tuple) else v)
    check(f"[4] {mt}: poisson_depth changes the loss", f(l_pd) != f(l_base),
          f"{f(l_base):.3f} -> {f(l_pd):.3f}")
    check(f"[4] {mt}: depth_gen=poisson changes the loss", f(l_dg) != f(l_base),
          f"{f(l_base):.3f} -> {f(l_dg):.3f}")

    # [5] and generation still works under both
    for tag, m in (("poisson_depth", pd_), ("depth_gen", dg)):
        with torch.no_grad():
            _, c = m.generate(0, 16, mode="prior", return_counts=True)
        check(f"[5] {mt}/{tag}: generates finite positive depths",
              bool(torch.isfinite(c).all()) and float(c.sum(-1).min()) > 0,
              f"mean N={float(c.sum(-1).mean()):.0f}")

print("\nFAILED" if fail else "\nALL PASS")
sys.exit(1 if fail else 0)
