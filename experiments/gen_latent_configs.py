#!/usr/bin/env python
"""Latent-side sweep: does anything on the u / eps side close LTN's generation gap?

MOTIVATION, measured 2026-09-11 on combined4 (see the decomposition in this
sweep's write-up). Two DIFFERENT defects were conflated before this:

  * RICHNESS is not a latent problem at all. LTN generates ~150 taxa against a
    real 64 under EVERY sampling mode -- prior u + prior eps, posterior u +
    posterior eps, and both mixtures -- identical to one decimal. Handing the
    model the correct latents changes richness by 0.1 taxa. It is the logistic-
    normal parameterisation being unable to put a leaf at zero when N ~ 4e7.
    No axis in this sweep can touch it; the tail temperature (scoring-time, and
    therefore free) is the only thing that has (-57% for LTN).

  * COMPOSITION is a latent problem, and it is eps, not u. Paired Bray-Curtis
    to each sample's own reconstruction: swapping eps posterior -> prior costs
    0.360, swapping u posterior -> prior costs 0.075. eps matters ~5x more.

So the sweep is aimed at eps, with the u-side axes kept as a CONTROL that is
expected to come back flat -- a negative result worth reporting, since those
are the axes a reader would assume were the problem.

SCOPE (widened 2026-09-12). This file now generates the sweeps behind three
thesis sections that were empty stubs, not just the original five-arm control:

    3.3.2  Loss Function              mrvi0p1 / mrvi1 / mrvi10,
                                      betaconst / betasig / betacyc
    3.3.3  Choice of Prior            ugauss / umog10 / vamp,
                                      udir1 / udirlearn (simplex latent)
    3.3.4  Random Effect Amortization amortmlp / amortuz

plus a `base` control arm. 12 arms x 6 likelihood families x 3 cohorts = 216
configs (``--stage u``), and 18 more for the Sigma(z) arm (``--stage hetero``).

THE TWO DIRICHLET ARMS WERE ADDED LATER (2026-09-23) and are emitted to their
OWN root, because the 216 cells above are already trained and scored:

    python experiments/gen_latent_configs.py --arms udir1,udirlearn \\
        --out-root configs/treevae/sec331_udir --run-root outputs/sec331_udir

They are listed in ARMS all the same, so the prior axis is described in one
place. The consequence to know: a plain ``--stage u`` regeneration into the
default root now writes 252 configs, which is more than
sec331_latent_{cmd,hmc}.sbatch's baked-in arrays cover (144 / 72). Those
wrappers warn about the shortfall rather than failing, so pass ``--arms`` when
adding an arm to a sweep that has already run, and use the sec331_udir_*.sbatch
wrappers for these two.

Read the two stages together: `hetero` is the eps-side axis the measurement
above points at, and `u` is the latent/objective side that the same measurement
predicts will be flat for richness. If that prediction holds, the sections get a
clean negative result with a measured reason, which is a better outcome than a
sweep that never asked.

NOT SWEPT, deliberately: ``psi_cov``. Section 3.3.1's axis A already varied the
covariance SHAPE over six settings and LTN's richness moved <5% within every
cohort (58.6-61.5 on combined10, 92.5-93.8 on combined4). Re-running it would
buy nothing.

Base cells are each likelihood's PROMOTED cell -- the simplest configuration
within 10% of that family's best gen_bray_curtis, the same rule
sec331_scoreboard.py --promote applies -- with free_bits forced to 0.

Usage:
    python experiments/gen_latent_configs.py --list
    python experiments/gen_latent_configs.py --stage hetero --list
    python experiments/gen_latent_configs.py \\
        --out-root configs/treevae/sec331_latent \\
        --run-root outputs/sec331_latent
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

#: matched to gen_sec331_configs._depth_override.
#: cMD only. HMC keeps its own observed per-sample depth: a flat 100k would
#: UPsample it (real median 35.8k over the retained genera, low tail ~11
#: reads), inventing counts the likelihood would then treat as observed.
DEFAULT_COUNT_DEPTH = {"cmd": 100_000, "hmc": None}

COHORTS = ("combined4", "healthy_nonnewborn", "hmc_qc")
#: Promotion-order, simplest first. Applied identically to cMD and HMC.
COV_ORDER = ["diag", "lowrank", "glasso1", "glasso10", "glasso100", "full"]
UZ_ORDER = ["linear", "film", "mlp", "xattn1", "attention", "mhattn"]
FAM = {"tree": "ltn", "flat": "ln", "dm_tree": "dtm", "dm_flat": "dm",
       "pln": "pln", "pln_tree": "plntree"}

#: the eps-side residual key, per model type. DM/DTM have no Gaussian residual
#: on the composition at all -- their dispersion is the conjugate draw -- so the
#: hetero arm does not apply to them.
#: VERIFIED against src/ before use -- an unsupported key would be accepted by
#: the config and SILENTLY IGNORED by the loader, producing an arm identical to
#: its own base cell under a name claiming otherwise. Only tree and flat have a
#: heteroscedastic residual implemented (psi_hetero / logit_hetero, 17 and 7
#: source references). ``phi_hetero`` and ``chain_hetero`` do NOT exist: zero
#: references anywhere in src/, so PLN and PLN-Tree get no hetero arm.
HETERO_KEY = {"tree": "psi_hetero", "flat": "logit_hetero",
              "pln": None, "pln_tree": None}

#: (tag, overrides, section). ONE FACTOR AT A TIME off the promoted base cell,
#: so every arm reads against the same reference and the array has no internal
#: dependencies -- the same discipline gen_sec331_configs.py uses for axes A-C.
#:
#: This covers thesis.tex sections 3.3.2-3.3.4, which were empty stubs. The
#: earlier version of this file had five arms and applied ``u_prior`` to "all"
#: model types, which was a NO-OP on five of the six: the loader forwarded
#: u_prior only for model_type=="tree", so LN/DM/DTM/PLN/PLN-Tree silently
#: trained an ordinary N(0, I) run. That is fixed (the prior now lives on
#: _CovVAEBase and common_kwargs forwards it for every family, pinned by
#: tests/test_u_prior.py), which is what makes a cross-family prior sweep
#: meaningful at all.
#:
#: PARSIMONY. The prior ladder is 1 -> 10 -> 100 components rather than a dense
#: grid: learned_gaussian IS the MoG at k=1, and VampPrior's 100 pseudo-inputs
#: are the high-capacity end. Three points bracket the capacity axis; a fourth
#: between them would not change which regime wins.
ARMS = [
    # --- control. The promoted cell itself at free_bits=0, so every arm below
    # has a same-cohort, same-family reference trained under this sweep's own
    # pins. Without it an arm can only be read against a sec331 number that may
    # have had free_bits=0.25, confounding the comparison.
    ("base",      {},                                                    "ctrl"),

    # --- 3.3.2 Loss Function: the MrVI latent-deviation weight, and the beta
    # schedule. kl_z_weight=1.0 reproduces MrVI's own formula exactly; 0.1 and
    # 10 bracket it by a decade each way. "0p1" not "0.1": the tag becomes a run
    # DIRECTORY name, and a dot there is one careless split(".")[0] away from
    # silently collapsing two arms into one path.
    ("mrvi0p1",   {"loss_mode": "elbo_mrvi", "kl_z_weight": 0.1},        "3.3.2"),
    ("mrvi1",     {"loss_mode": "elbo_mrvi", "kl_z_weight": 1.0},        "3.3.2"),
    ("mrvi10",    {"loss_mode": "elbo_mrvi", "kl_z_weight": 10.0},       "3.3.2"),
    # "linear" is the repo default and is what `base` already runs, so it is not
    # repeated here. "constant" removes the warmup entirely (the strongest KL
    # from step 1); "sigmoid" and "cyclical" are the two annealing shapes
    # train_treevae._beta_for_epoch implements.
    ("betaconst", {"beta_schedule": "constant"},                         "3.3.2"),
    ("betasig",   {"beta_schedule": "sigmoid"},                          "3.3.2"),
    ("betacyc",   {"beta_schedule": "cyclical"},                         "3.3.2"),

    # --- 3.3.3 Choice of Prior: p(u), from one fitted Gaussian up to a
    # mixture-of-posteriors. All three REPLACE the N(0, I) the decoder is
    # otherwise sampled against at generation time.
    ("ugauss",    {"u_prior": "learned_gaussian"},                       "3.3.3"),
    ("umog10",    {"u_prior": "learned_mog", "u_prior_components": 10},  "3.3.3"),
    ("vamp",      {"u_prior": "vamp", "n_pseudo": 100},                  "3.3.3"),
    # The Dirichlet arms answer a different question from the three above, which
    # all keep u in R^L and only vary the DENSITY over it. These change the
    # latent's support to the simplex, with q(u|x,s) = Dir(alpha(x,s)) and an
    # analytic Dirichlet-Dirichlet KL, so a prior draw cannot land off the
    # manifold the decoded composition lives on. "udir1" fixes the prior at
    # Dir(1,...,1) -- uniform on the simplex, the analogue of N(0, I) and the
    # isotropic reference for this axis; "udirlearn" fits the concentration, so
    # the pair separates "the simplex helps" from "a fitted simplex prior
    # helps", exactly as base/ugauss does on the Gaussian side.
    ("udir1",     {"u_prior": "dirichlet"},                              "3.3.3"),
    ("udirlearn", {"u_prior": "learned_dirichlet"},                      "3.3.3"),

    # --- 3.3.4 Random Effect Amortization: p(r|u,b) / q(r|x,u,b) instead of the
    # fixed per-level context. The two conditioners are the whole axis --
    # "mlp" is the light default, "uz" reuses the cell's own cross-attention.
    ("amortmlp",  {"latent_batch_re_mode": "amortized",
                   "latent_batch_re_conditioner": "mlp"},                "3.3.4"),
    ("amortuz",   {"latent_batch_re_mode": "amortized",
                   "latent_batch_re_conditioner": "uz"},                 "3.3.4"),
]


def promoted_base_cells():
    """Each (cohort, family)'s promoted cell: simplest within 10% of its best."""
    import pandas as pd
    rows = []
    for root in ("sec331", "sec331_pln"):
        for f in glob.glob(f"outputs/{root}/*/*/metrics_paper.json"):
            rd = os.path.dirname(f)
            run, coh = os.path.basename(rd), rd.split("/")[2]
            if coh not in COHORTS:
                continue
            cf = glob.glob(f"configs/treevae/{root}/*/{run}.json")
            if not cf:
                continue
            c = json.load(open(cf[0]))
            mt = c.get("model")
            # the sec331 pln/plntree cells are the PRE-REWRITE Poisson-root
            # aliases; sec331_pln holds the published models. Never mix them.
            if root == "sec331" and mt in ("pln", "pln_tree"):
                continue
            cv = (c.get("psi_cov") or c.get("logit_cov") or c.get("phi_cov")
                  or c.get("chain_cov") or "n/a")
            if cv == "glasso":
                cv = f"glasso{c.get('glasso_lambda'):g}"
            rows.append(dict(cohort=coh, family=FAM[mt], model=mt, cfg=cf[0],
                             covshape=cv, uz=c.get("uz_type"),
                             gen_bc=json.load(open(f))["gen_bray_curtis"]))
    df = pd.DataFrame(rows)
    out = []
    for (_c, _f), g in df.groupby(["cohort", "family"]):
        best = g.gen_bc.min()
        tied = g[g.gen_bc <= best + 0.10 * abs(best) + 1e-6].copy()
        tied["simp"] = [(COV_ORDER.index(x) if x in COV_ORDER else 9,
                         UZ_ORDER.index(u) if u in UZ_ORDER else 9)
                        for x, u in zip(tied["covshape"], tied["uz"])]
        out.append(tied.sort_values(["simp", "gen_bc"]).iloc[0])
    return out


def build(run_root):
    cells = []
    for b in promoted_base_cells():
        base = json.load(open(b.cfg))
        for tag, over, section in ARMS:
            cfg = dict(base)
            # free_bits and a fitted prior are mutually exclusive (the floor
            # clamps a per-dimension KL against a factorised standard normal),
            # and loader.build_vae now refuses the combination outright. Every
            # arm is pinned to 0 so the prior arms are legal and the whole sweep
            # shares one setting of it.
            cfg["free_bits"] = 0.0
            # Match the main sweep's 2026-09-23 default: N is MODELLED, not
            # conditioned on. The four families that would otherwise take N as
            # given get the log-normal Poisson root; pln/plntree refuse the flag
            # because they already model N (two competing depth models).
            # Depth default, matched to gen_sec331_configs: a flat 100,000
            # reads per sample. The promoted base cells were trained at real
            # depth, so this has to be overwritten explicitly or the follow-ups
            # would sit in a different depth regime from the main matrix they
            # are read against.
            _ov = DEFAULT_COUNT_DEPTH["hmc" if b.cohort.startswith("hmc") else "cmd"]
            if _ov is not None:
                cfg["count_depth"] = _ov
            cfg.pop("poisson_depth", None)   # needs a real depth distribution
            cfg.update(over)
            name = f"{b.cohort}_{b.family}_{tag}"
            cfg["out_dir"] = f"{run_root}/{b.cohort}/{name}"
            cfg["_model_tag"] = b.family
            cfg["_section"] = section
            cfg["_arm"] = tag
            cfg["_comment"] = (
                f"thesis section {section} sweep, arm={tag}. Base = "
                f"{b.family}'s PROMOTED cell on {b.cohort} "
                f"({b.covshape}/{b.uz}, gen_bray_curtis={b.gen_bc:.4f}), "
                f"free_bits forced to 0. Overrides: {over or 'none (control)'}. "
                "See gen_latent_configs.py's docstring for why richness cannot "
                "move on this axis and composition might.")
            cells.append((name, cfg, b.cohort))
    return cells


#: The covariance shapes that HAVE an L(z) to amortise. "diag" is included as
#: the control: Sigma(z) = diag(d(z)) is still per-sample, just without
#: cross-node structure, so it separates "amortising the SCALE helps" from
#: "amortising the CORRELATIONS helps".
HETERO_COVS = ("diag", "lowrank", "full")


def build_hetero(run_root):
    """Section 3.3.1's axis-A cells, with psi_hetero/logit_hetero turned on.

    Generated fresh rather than reusing configs/treevae/sweep_sigz, whose
    hetero arm covers the same ground: those configs train for 300 epochs and
    sec331 extended the Gaussian families to 600 because they were still
    setting validation minima at 295-298, so reusing them would under-train
    every cell and the comparison against axis A would be confounded.
    """
    cells = []
    for coh in COHORTS:
        for mt, fam, cov_key, het_key in (("tree", "ltn", "psi_cov", "psi_hetero"),
                                          ("flat", "ln", "logit_cov", "logit_hetero")):
            for cov in HETERO_COVS:
                src = (ROOT / "configs" / "treevae" / "sec331" /
                       ("hmc" if coh.startswith("hmc") else "cmd") /
                       f"{coh}_{fam}_{cov}_uzmhattn.json")
                if not src.exists():
                    print(f"  (skip: no axis-A base at {src.name})")
                    continue
                cfg = json.loads(src.read_text())
                cfg[het_key] = True
                cfg["free_bits"] = 0.0
                # Same Poisson-root default as build(): N is MODELLED. ltn/ln
                # both condition on N otherwise, and this stage is read against
                # the main matrix, which now carries the head.
                _ov = DEFAULT_COUNT_DEPTH["hmc" if coh.startswith("hmc") else "cmd"]
                if _ov is not None:
                    cfg["count_depth"] = _ov
                cfg.pop("poisson_depth", None)
                name = f"{coh}_{fam}_{cov}_het"
                cfg["out_dir"] = f"{run_root}/{coh}/{name}"
                cfg["_model_tag"] = fam
                cfg["_comment"] = (
                    f"eps-side sweep: section-3.3.1 axis-A cell "
                    f"{src.stem} with {het_key}=true, i.e. Sigma becomes a "
                    "function of z. Everything else is that cell's own pins, so "
                    "this reads DIRECTLY against the axis-A number already on "
                    "disk. The previous sweep of this axis (sweep_sigz, 168 "
                    "configs) is VOID: all 134 trained runs had max|L| == 0.0 "
                    "exactly, because L enters the KL only through L L^T and "
                    "zero-init is therefore a fixed point (fixed 2026-08-23).")
                cells.append((name, cfg, coh))
    return cells


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-root", default="configs/treevae/sec331_latent")
    p.add_argument("--run-root", default="outputs/sec331_latent")
    p.add_argument("--list", action="store_true")
    p.add_argument("--stage", choices=("u", "hetero"), default="u",
                   help="'u' = the latent-side control arms off each promoted "
                        "cell; 'hetero' = axis A with Sigma(z) turned on")
    p.add_argument("--arms", default="",
                   help="comma-separated ARM tags to emit (default: all). Use "
                        "this to add an arm to an already-trained sweep without "
                        "rewriting the configs of the cells that are done.")
    a = p.parse_args()
    cells = build(a.run_root) if a.stage == "u" else build_hetero(a.run_root)
    if a.arms:
        want = [t for t in a.arms.split(",") if t]
        unknown = set(want) - {t for t, _, _ in ARMS}
        if unknown:
            raise SystemExit(f"unknown arm tags: {sorted(unknown)}; "
                             f"known: {[t for t, _, _ in ARMS]}")
        cells = [c for c in cells if c[1].get("_arm") in want]
        if not cells:
            raise SystemExit(f"--arms {a.arms} selected no cells in stage {a.stage!r}")
    groups = {}
    for name, cfg, coh in cells:
        groups.setdefault("hmc" if coh.startswith("hmc") else "cmd", []).append((name, cfg))
    for g, items in sorted(groups.items()):
        d = ROOT / a.out_root / g
        if not a.list:
            d.mkdir(parents=True, exist_ok=True)
            for name, cfg in items:
                (d / f"{name}.json").write_text(json.dumps(cfg, indent=2) + "\n")
        print(f"{g}: {len(items)} configs" + ("" if a.list else f" -> {a.out_root}/{g}"))
        if a.list:
            for name, _ in items:
                print(f"    {name}")
    print(f"\ntotal: {len(cells)} configs")
    for g, items in sorted(groups.items()):
        print(f"  submit {g}: --array=0-{len(items)-1}")


if __name__ == "__main__":
    main()
