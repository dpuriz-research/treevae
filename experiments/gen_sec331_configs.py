#!/usr/bin/env python
"""Generate the section-3.3.1 (Likelihoods) sweep: LN/LTN vs DM/DTM, on the
three measures thesis.tex defines (Ground Truth Evaluation, Generative Fidelity,
Batch Predictability), across all five cohorts.

WHY THIS SWEEP NEEDS ITS OWN GENERATOR, AND ITS OWN EXPLICIT KEYS
-----------------------------------------------------------------
``loader.model_extras`` defaults ``psi_dist``/``logit_dist`` to ``"dirichlet"``
for any config that stays silent about them.  Under that default:

  * ``model="tree"`` decodes Beta concentrations and scores counts with
    ``betabinom_tree_loglik`` -- the SAME likelihood ``dm_tree``/DTM uses.  It
    is not a logistic-tree-normal, so an "LTN vs DTM" row would compare DTM to
    DTM-plus-a-dead-latent.
  * ``model="flat"`` likewise becomes a Dirichlet-multinomial, not a
    logistic-normal.
  * the psi/logit residual eps is drawn and charged a KL, but its realized value
    never reaches the decoder (``_psi_cond`` returns h_dec alone while
    ``psi_eps_to_mlp`` is False), so ``psi_cov``/``logit_cov`` -- diag, lowrank,
    full, glasso and every glasso_lambda -- CANNOT move the generative
    distribution.  A covariance sweep under those defaults measures nothing.

Verified directly: with a silent config, ``max|props(eps=0) - props(eps=5)|``
is exactly 0.0 for both families.

So this generator uses the DEDICATED explicit-residual classes for the
logistic-normal family -- ``ltn_cov`` (LTNCovVAE) and ``ln_cov`` (LNCovVAE),
where psi = mu(z) + eps with eps ~ N(0, Sigma) really is the model -- and names
every relevant key explicitly rather than inheriting a default.

DESIGN: one factor at a time around a shared reference cell
-----------------------------------------------------------
A full crossing of 4 axes would be ~1,500 cells.  Instead every axis is swept
through ONE shared reference cell, so each axis is read against a common
baseline and the whole array is independent (no stage waits on another's
result):

    batch-map reference = uz_type "mhattn" with GL(lambda=1) for LN/LTN/PLN
                          and full transition covariance for PLN-Tree

  A  output covariance   diag | lowrank | full | glasso(lambda=1,10,100)
                          -- LN / LTN / PLN; PLN-Tree takes diag | lowrank |
                          full only (its covariance is a per-LEVEL transition
                          kernel, which a graphical-lasso prior on one global
                          precision matrix does not describe)
  B  batch-effect decoder linear | film | mlp | xattn1 | mhattn | attention
                          -- every family
  C  likelihood family    LN vs LTN vs PLN vs PLN-Tree vs DM vs DTM, plus the
                          Poisson-start ablation of LN/LTN (one cell each)

The ENCODER's posterior q(u | x, s) is a per-sample (amortized) DIAGONAL
Gaussian in every cell -- ``enc_logvar(h)`` gives each sample its own variance
per latent dimension.  That is the shared default across all six families and is
NOT an axis here.

Four things separate the six likelihoods, and only the first two are swept:
  * LN / LTN condition on the depth N and put a Gaussian on the composition;
  * PLN / PLN-Tree model ABSOLUTE counts, as their papers define them (pln.py,
    rewritten 2026-09-08): PLN puts one joint Gaussian on the K taxon log-rates
    and Poisson counts on top of it; PLN-Tree (arXiv 2406.17361) puts a latent
    Gaussian Markov chain down the tree LEVELS with a Poisson root.  N is a
    consequence of the model in both, never an input;
  * DM / DTM are conjugate and have no output-covariance axis at all -- their
    dispersion IS the Dirichlet/Beta, which is the point of the contrast, so
    axis A does not apply to them;
  * tree vs tree-free is the phylogeny contrast, paired within each row
    (LN/LTN, PLN/PLN-Tree, DM/DTM).

THE POISSON-START ABLATION (``ltn_pois`` / ``ln_pois``)
--------------------------------------------------------
Until 2026-09-08 the names ``pln``/``pln_tree`` meant something else in this
repo: LN/LTN with a SCALAR log-normal Poisson head bolted on for the total
(phi_0|z ~ N(mu_0(z), sigma_0^2), N|phi_0 ~ Poisson(exp(phi_0))), composition
untouched.  That is not multivariate PLN -- phi_0 is a free latent rather than
log sum_k exp(phi_k) of the same jointly Gaussian K-vector -- but it IS the
clean one-factor "is N modelled or conditioned on?" contrast against LN/LTN, so
it survives as ``poisson_depth=true`` on those two classes and gets one cell
per cohort here, at the reference covariance and conditioner.  Read it against
that cohort's ``ltn``/``ln`` reference cell (the only difference is the head)
and against ``plntree``/``pln`` (which model N as part of the likelihood).
Cohorts whose ``count_depth`` is a fixed integer are skipped: every row then
carries the same N by construction and there is no depth distribution to fit.

DM/DTM run at ``free_bits=0`` in the swept cells, with one extra
``free_bits=0.25`` anchor cell per cohort -- CLAUDE.md documents that floor as
what actually batch-corrects u for the conjugate family, which measure 3 reads
out directly.

EVERYTHING ELSE IS PINNED, deliberately:
  loss_mode="elbo"        the MrVI penalty is section 3.3.2
  u_prior="standard"      the prior is section 3.3.3
  zero_inflated=false     the gate is a separate mechanism from the likelihood,
                          and this repo's own history shows it dominates and
                          confounds every LTN result it touches
  sample_mode="iid", one_per_subject   the cohort definition of section 3.2
  count_depth             each cohort's own real-depth setting; N is section
                          3.3.1's third stage (--stage depth)

Cohort definitions are READ FROM THE EXISTING CATALOG rather than retyped, so
the cohorts are bit-identical to the ones thesis.tex's Table 3.1 reports.

Usage
-----
    python experiments/gen_sec331_configs.py                  # stages A/B/C/E
    python experiments/gen_sec331_configs.py --list           # dry run
    python experiments/gen_sec331_configs.py --stage depth \\
        --scoreboard outputs/sec331/_paper_metrics_scoreboard.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = ROOT / "configs" / "treevae" / "sec331"
RUN_ROOT = "outputs/sec331"
#: Mutable so a re-sweep of one family can be written to its OWN run root. The
#: 2026-09-08 PLN rewrite made the trained pln/plntree cells stale, and their
#: config names are unchanged, so emitting them at the default root would
#: silently overwrite 110 run dirs that thesis.tex tables 1-11 still cite.
_run_root = RUN_ROOT

#: cohort -> the catalog config its DATA keys are copied from.  Reading these
#: instead of restating them is what guarantees the sweep's cohorts are the
#: cohorts Table 3.1 describes.
COHORT_BASE = {
    "combined4":          "configs/treevae/gold/combined4_ltn_iid_elbo.json",
    "combined10":         "configs/treevae/combined10_linear/combined10_ltn_linear_iid_elbo.json",
    "disease_nonnewborn": "configs/treevae/gold/disease_nonnewborn_ltn_iid_elbo.json",
    "healthy_nonnewborn": "configs/treevae/gold/healthy_nonnewborn_ltn_iid_elbo.json",
    "hmc_qc":             "configs/treevae/sweep_hmc_qc/hmc_qc_ltn_elbo.json",
}

#: which SLURM array a cohort belongs to.  HMC is ~100k samples against
#: cMD's 1.3k-10k and needs a much longer walltime, and the sbatch contract is
#: one array per config directory, so they are emitted separately.
COHORT_GROUP = {c: ("hmc" if c.startswith("hmc") else "cmd") for c in COHORT_BASE}

# cMD Gaussian-composition runs were still setting new validation minima at
# epochs 295--298 under the old 300-epoch cap, so they could never accumulate
# the configured 60 no-improvement epochs needed for a clean early stop.  Give
# them enough room to converge while retaining the separately measured HMC
# budget: HMC is ~100k samples and has not shown evidence for a higher cap.
EPOCHS_BY_GROUP = {"cmd": 600, "hmc": 150}

#: keys a base config may carry that this sweep sets itself (or that would
#: contradict its pins).  Dropped before the overlay so nothing leaks through.
DROP_KEYS = (
    "model", "uz_type", "uz_kwargs", "psi_cov", "glasso_lambda", "psi_noise_rank",
    "psi_explicit_effects", "psi_cov_effect", "psi_dist", "psi_eps_to_mlp",
    "psi_hetero", "psi_iso_weight", "logit_explicit_effects", "logit_cov",
    "logit_dist", "logit_eps_to_mlp", "logit_hetero", "logit_noise_rank",
    "enc_cov", "enc_cov_rank", "free_bits", "depth_gen", "zero_inflated",
    "zi_mode", "zi_gate_source", "zi_objective", "loss_mode", "kl_z_weight",
    "u_prior", "u_prior_components", "subsample", "out_dir", "_comment",
    "_model_tag",
    # the PLN family's own keys, and the Poisson-start ablation's
    "phi_cov", "phi_noise_rank", "chain_cov", "chain_rank", "chain_hidden",
    "chain_rnn_hidden", "poisson_depth", "init_log_rate",
)

PINS = {
    "loss_mode": "elbo",
    "sample_mode": "iid",
    "zero_inflated": False,
    "u_prior": "standard",
}

# ``cell`` retains low-rank as its explicit fallback because the rarefaction
# and Poisson-start ablations were designed at rank 8.  Axis B must not inherit
# that fallback: the thesis design fixes the richest supported homoscedastic
# covariance while varying the conditioner.
REF_PSI_COV, REF_UZ = "lowrank", "mhattn"
CONDITIONER_COV = {
    "ltn": ("glasso", 1.0),
    "ln": ("glasso", 1.0),
    "pln": ("glasso", 1.0),
    # A PLN-Tree covariance is a decoded per-level transition kernel, not one
    # global precision matrix, so graphical lasso is not defined for it.
    # "full" and NOT "lowrank", and this is FORCED, not a preference: this
    # stage writes into the EXISTING outputs/sec331_100k run root, whose axis B
    # already covers PLN-Tree at the rank-8 reference covariance. Emitting
    # lowrank here would regenerate the very cells the main matrix has trained
    # -- 25 exact out_dir collisions -- so the repair would either no-op or
    # retrain over them. Changed to lowrank once and reverted for this reason.
    "plntree": ("full", None),
}

#: (tag, psi_cov, glasso_lambda) -- the output-covariance axis (LN/LTN only).
COV_ARM = [("diag", "diag", None), ("lowrank", "lowrank", None),
           ("full", "full", None), ("glasso1", "glasso", 1.0),
           ("glasso10", "glasso", 10.0), ("glasso100", "glasso", 100.0)]
UZ_ARM = ["linear", "film", "mlp", "xattn1", "mhattn", "attention"]

#: tag -> (model_type, covariance config key, human label).
#: LTN is TreeRatioVAE and LN is FlatVAE -- the canonical classes -- under
#: ``psi_dist``/``logit_dist`` = "legacy", where psi/logits = mu(z) + eps with
#: eps ~ N(0, Sigma). PLN and PLN-Tree are their own classes (pln.py), each
#: naming its covariance differently because the object differs: ``phi_cov`` is
#: PLN's Sigma over the K taxon LOG-RATES, ``chain_cov`` is PLN-Tree's
#: per-level transition kernel, ``psi_cov`` is over the K-1 node log-odds and
#: ``logit_cov`` over the K logits.
MODELS = {
    "ltn":      ("tree",     "psi_cov",   "LTN — tree-ratio Binomial cascade, psi = mu(z) + eps, eps ~ N(0, Sigma); N conditioned on"),
    "ln":       ("flat",     "logit_cov", "LN — flat softmax/Multinomial, logits = mu(z) + eps, eps ~ N(0, Sigma); N conditioned on"),
    "plntree":  ("pln_tree", "chain_cov", "PLN-Tree — latent Gaussian Markov chain down the tree levels, Poisson root (arXiv 2406.17361)"),
    "pln":      ("pln",      "phi_cov",   "PLN — multivariate Poisson log-normal: phi ~ N(mu(z), Sigma), X_k ~ Poisson(exp(phi_k))"),
    "ltn_pois": ("tree",     "psi_cov",   "LTN + Poisson start — LTN's composition with a log-normal Poisson head for the total (ablation, not PLN)"),
    "ln_pois":  ("flat",     "logit_cov", "LN + Poisson start — LN's composition with a log-normal Poisson head for the total (ablation, not PLN)"),
    "dtm":      ("dm_tree",  None,        "DTM — Dirichlet-tree multinomial, per-node Beta-Binomial"),
    "dm":       ("dm_flat",  None,        "DM — tree-free Dirichlet-Multinomial"),
}
#: families carrying an EXPLICIT Gaussian residual on the composition, so the
#: output-covariance axis (A) applies to them.
GAUSSIAN_COMPOSITION = ("ltn", "ln", "plntree", "pln")
CONJUGATE = ("dtm", "dm")
#: the Poisson-start ablation -- one reference cell each, see the docstring.
POISSON_START = ("ltn_pois", "ln_pois")
#: model tags whose covariance key names a per-LEVEL transition kernel rather
#: than one global covariance, so the glasso arms of axis A do not apply.
NO_GLASSO = ("plntree",)

#: the depth stage (--stage depth): what N is.  "real" is each cohort's own
#: data-derived default (per-row n_reads / observed counts, bootstrapped per
#: batch at generation); "poisson" fits N ~ Poisson(lambda_b) with lambda
#: estimated from the objective (model.depth_loss).
DEPTH_ARM = [("fixed1k", 1_000, "empirical"), ("fixed10k", 10_000, "empirical"),
             ("fixed100k", 100_000, "empirical"), ("fixed1m", 1_000_000, "empirical"),
             ("real", None, "empirical"), ("poisson", None, "poisson")]


#: Overrides the cohort catalog's own ``count_depth`` for every generated cell
#: (--count-depth). Set to 100000 for the fixed-depth re-run: the catalog says
#: "n_reads" for cMD, i.e. each row's real depth, median 29-43 MILLION reads,
#: and that choice is entangled with the results -- at N~4e7 a taxon at
#: probability 1e-9 is still detected, which is most of why the Gaussian
#: families overshoot richness. A flat 100k is the regime the sweep was assumed
#: to be in before 2026-09-02.
#:
#: NOT applied by the two depth-axis stages (rootdepth, rarefy): varying N is
#: what they are for, so they keep passing their own value explicitly.
#: DEFAULT 2026-09-23: a FLAT 100,000 reads per sample for every cohort, which is
#: what the sweep was assumed to be in before the 2026-09-02 flip to real depth.
#: --count-depth n_reads restores each cohort's own real per-sample depth.
_depth_override = {"cmd": 100_000, "hmc": None}

#: Fixed depth is REFUSED for pln/pln_tree by default, because those model N and
#: a constant N is a point mass their Poisson root cannot match (see cell()).
#: --allow-fixed-depth-pln overrides that for a deliberately uniform-depth sweep,
#: where the alternative is dropping two of the six likelihoods entirely. The
#: cost is real and should be reported: at a fixed N every row pays a constant
#: ~0.5*log(2*pi*N) nats (~6.4 at 100k) that no parameter can remove, so PLN and
#: PLN-Tree spend capacity matching a total they cannot match.
_allow_fixed_depth_pln = False

#: DEFAULT CHANGED 2026-09-23: N is MODELLED, not conditioned on, in every cell
#: of the main sweeps. The four families that would otherwise take N as given
#: (LN, LTN, DM, DTM) get the scalar log-normal Poisson root,
#:     phi_0|z ~ N(mu_0(z), sigma_0^2),   N|phi_0 ~ Poisson(exp(phi_0)),
#: which is what ``poisson_depth=True`` builds (model._init_common / depth.py).
#: PLN and PLN-Tree already model N by construction and REFUSE the flag -- two
#: competing depth models -- so they are skipped here and reach the same regime
#: by their own route. The result is that every default cell models N, which is
#: what makes the six likelihoods comparable on this axis at all.
#:
#: Fixed depths and plain observed-depth conditioning are no longer the default
#: anywhere; they survive as the ROOT-COUNT ABLATION (--stage rootdepth), which
#: sets poisson_depth per arm explicitly and is unaffected by this.
#:
#: Requires a real per-sample depth: at a fixed count_depth every row carries the
#: same N, and a Poisson root fitted to a point mass pays a constant penalty it
#: cannot reduce. cell() raises rather than emitting that combination.
#: OFF with a fixed default depth: the Poisson root models N, and at a flat
#: 100k every row carries the same N, so the root fits a point mass and pays a
#: constant ~0.5*log(2*pi*N) ~ 6.4 nats/row it cannot reduce. Turn it on only
#: together with --count-depth n_reads.
_poisson_root_default = False

#: The families the default applies to: everything that otherwise conditions on
#: N. ltn_pois/ln_pois already set the flag themselves and pln/plntree refuse it.
POISSON_ROOT_DEFAULT_FAMILIES = ("ltn", "ln", "dtm", "dm")


def base_config(cohort: str) -> dict:
    cfg = json.loads((ROOT / COHORT_BASE[cohort]).read_text())
    for k in DROP_KEYS:
        cfg.pop(k, None)
    cfg.update(PINS)
    cfg["epochs"] = EPOCHS_BY_GROUP[COHORT_GROUP[cohort]]
    ov = (_depth_override.get(COHORT_GROUP[cohort])
          if isinstance(_depth_override, dict) else _depth_override)
    if ov is not None:
        cfg["count_depth"] = ov
    return cfg


def cell(cohort, model_tag, *, psi_cov=REF_PSI_COV, glasso_lambda=None,
         uz=REF_UZ, free_bits=None, count_depth=None, rarefy_frac=None,
         min_rarefied_depth=None, depth_gen=None, poisson_depth=None,
         tag_extra="", axis=""):
    """One config dict + its run name."""
    mtype, cov_key, label = MODELS[model_tag]
    cfg = base_config(cohort)
    cfg["model"] = mtype
    cfg["uz_type"] = uz
    if cov_key is not None:
        # The residual IS the model for these, so name every key rather than
        # inheriting: psi_dist/logit_dist="legacy" is what makes
        # psi = mu(z) + eps (and what makes the covariance reach generation at
        # all -- see the module docstring), and it is stated explicitly here so
        # this sweep is reproducible whatever the loader default later becomes.
        cfg[cov_key] = psi_cov
        if psi_cov == "lowrank":
            cfg[{"psi_cov": "psi_noise_rank", "logit_cov": "logit_noise_rank",
                 "phi_cov": "phi_noise_rank", "chain_cov": "chain_rank"}[cov_key]] = 8
        if glasso_lambda is not None:
            cfg["glasso_lambda"] = glasso_lambda
        if cov_key == "psi_cov":
            cfg["psi_explicit_effects"] = True
            cfg["psi_cov_effect"] = False    # keep the decoder covariate-free
            cfg["psi_dist"] = "legacy"
        elif cov_key == "logit_cov":
            cfg["logit_explicit_effects"] = True
            cfg["logit_dist"] = "legacy"
        # phi_cov / chain_cov need no such statement: PLN and PLN-Tree have one
        # output distribution each (Poisson on absolute counts), so there is no
        # *_dist default that could silently change what the model IS.
        if model_tag in POISSON_START:
            cfg["poisson_depth"] = True
    else:
        cfg["free_bits"] = 0.0 if free_bits is None else free_bits
    if psi_cov == "glasso" and model_tag in NO_GLASSO:
        # chain_cov names a per-LEVEL transition kernel decoded from the previous
        # layer, not one global precision matrix, so an L1 prior on it is not
        # defined -- PLNTreeVAE refuses it in the constructor. Callers must map
        # to an expressible form BEFORE calling; emitting it here would write a
        # config that crashes at train time, silently costing a whole array.
        raise ValueError(
            f"{model_tag}: glasso is not expressible as a {cov_key}; pass "
            "psi_cov='full' (or 'diag') for this family")
    if (count_depth is not None and not isinstance(count_depth, str)
            and mtype in ("pln", "pln_tree") and not _allow_fixed_depth_pln):
        # A fixed count_depth resamples EVERY row to the same N (verified:
        # sd == 0, one unique row-sum), and pln/pln_tree MODEL N.
        #
        # This is a SPEED BUMP, not a claim of invalidity. An earlier version of
        # this comment said fitting a Poisson to a point mass was "impossible by
        # construction". That was wrong: both families train fine at a fixed
        # depth (verified, 2 epochs at depth=1000, combined4). What it costs is
        # an irreducible CONSTANT -- at the optimum lambda = N the Poisson term
        # is -log P(X=N) = 0.5*log(2*pi*N) exactly (checked against
        # scipy.stats.poisson: 4.373 at 1k, 6.675 at 100k, 7.827 at 1M, +1.15
        # nats per decade). Two consequences, and only these two:
        #   * The REPORTED metrics are unaffected. gen_bray_curtis and richness
        #     RMSE are computed on compositions, not on likelihood, so the depth
        #     offset never enters them.
        #   * A LIKELIHOOD table across depth rungs carries that +1.15/decade
        #     offset by construction -- note or subtract it there. For scale it
        #     is 4.4 nats of a measured 1856 nats/row total (combined4 PLN at
        #     N=1k), i.e. 0.24% of the objective.
        # What IS idle at a fixed depth is the Poisson root itself: the data's
        # depth variance is 0 while the model's is lambda, so the family's
        # depth-modelling capacity has nothing to explain. That bounds what the
        # arm can TEACH you, not whether it is valid; --stage rarefy is where
        # that capacity is actually exercised.
        # Fixed depths are fine for every family that
        # CONDITIONS on N (ltn/ln/dtm/dm) -- there a constant N is just a design
        # choice, not a target the likelihood has to match.
        raise ValueError(
            f"{model_tag}: count_depth={count_depth!r} is a FIXED depth, which "
            f"makes N constant, but {mtype} models N. Use the cohort's real "
            "per-sample depth instead (the main-matrix cell already is that).")
    if rarefy_frac is not None and float(rarefy_frac) != 1.0:
        # Rarefaction scales the row's OWN depth, so it needs a real per-sample
        # depth to scale. On a fixed count_depth it would silently become just
        # another fixed depth.
        if not isinstance(count_depth, str):
            raise ValueError(
                f"{model_tag}: rarefy_frac={rarefy_frac} needs a real per-sample "
                f"count_depth, got {count_depth!r}.")
        cfg["rarefy_frac"] = float(rarefy_frac)
    if min_rarefied_depth is not None:
        if rarefy_frac is None or int(min_rarefied_depth) < 1:
            raise ValueError(
                "min_rarefied_depth needs rarefy_frac and must be at least 1")
        cfg["min_rarefied_depth"] = int(min_rarefied_depth)
    if count_depth is not None:
        cfg["count_depth"] = count_depth
    # base_config already applied --count-depth; a cell that passes its own
    # value (the depth-axis stages) overrides it, which is the intended order.
    if depth_gen is not None:
        cfg["depth_gen"] = depth_gen
    if (_poisson_root_default and poisson_depth is None
            and model_tag in POISSON_ROOT_DEFAULT_FAMILIES):
        # The main-sweep default: model N rather than condition on it.
        if not isinstance(cfg["count_depth"], str):
            raise ValueError(
                f"{model_tag}: the Poisson root default needs a real per-sample "
                f"count_depth, got {cfg['count_depth']!r}. Pass "
                "--no-poisson-root-default for a fixed-depth sweep.")
        cfg["poisson_depth"] = True
    if poisson_depth is not None:
        cfg["poisson_depth"] = bool(poisson_depth)

    parts = [cohort, model_tag]
    if cov_key is not None:
        parts.append(f"glasso{glasso_lambda:g}" if psi_cov == "glasso" else psi_cov)
    parts.append(f"uz{uz}")
    if tag_extra:
        parts.append(tag_extra)
    name = "_".join(parts)
    cfg["out_dir"] = f"{_run_root}/{cohort}/{name}"
    cfg["_model_tag"] = model_tag
    cfg["_comment"] = (
        f"section-3.3.1 sweep, axis={axis or 'reference'}. cohort={cohort}; "
        f"model={model_tag} ({label}); output covariance="
        f"{psi_cov if cov_key is not None else 'n/a (conjugate)'} ({cov_key})"
        + (f", glasso_lambda={glasso_lambda:g}" if glasso_lambda is not None else "")
        + ("; N is MODELLED by a log-normal Poisson head on the total "
           "(poisson_depth ablation; the composition model is unchanged)"
           if model_tag in POISSON_START else "")
        + f"; batch-effect decoder uz_type={uz}; encoder posterior q(u|x,s)="
          "per-sample diagonal Gaussian (the shared default)"
        + (f"; free_bits={cfg.get('free_bits')}" if model_tag in CONJUGATE else "")
        + (f"; count_depth={cfg['count_depth']!r}" if count_depth is not None else "")
        + (f"; rarefy_frac={rarefy_frac:g}" if rarefy_frac is not None else "")
        + (f"; min_rarefied_depth={min_rarefied_depth}"
           if min_rarefied_depth is not None else "")
        + (f"; depth_gen={depth_gen}" if depth_gen else "")
        + ("; N is MODELLED as a Poisson on a z-conditioned log-normal root "
           "rate (poisson_depth), the PLN root WITHOUT PLN-Tree's level chain"
           if poisson_depth else "")
        + ". Gate off, loss_mode=elbo, u_prior=standard — see "
          "experiments/gen_sec331_configs.py for what is pinned and why. "
          "Scored by experiments/evaluate_paper_metrics.py on the three "
          "measures thesis.tex section 3.1.2 defines.")
    return name, cfg


def filter_families(cells, families):
    """Keep only cells whose model tag is in ``families`` (None = keep all)."""
    if not families:
        return cells
    keep = set(families)
    unknown = keep - set(MODELS)
    if unknown:
        raise SystemExit(f"unknown model tags: {sorted(unknown)}; "
                         f"choose from {sorted(MODELS)}")
    return [(n, c) for n, c in cells if c.get("_model_tag") in keep]


#: Root-count arms for the families that CONDITION on N (--stage rootdepth).
#: Two distinct Poisson mechanisms, deliberately kept as separate arms because
#: they are different models:
#:   Npoisrate  depth_gen="poisson"  -- N ~ Poisson(lambda_b), ONE free rate per
#:              batch, estimated from the objective. Independent of the sample's
#:              own latent state, so it models STUDY-level depth.
#:   Npoisroot  poisson_depth=True   -- N | phi0 ~ Poisson(exp(phi0)),
#:              phi0 ~ N(mu0(z), sigma0^2). Per-sample and z-conditioned, and
#:              Poisson-LOGNORMAL so it can carry real depth over-dispersion.
#:              The ROOT is the same construction PLN-Tree uses for its first
#:              layer, and the composition model is untouched.
#:              DO NOT READ THAT AS A CROSS-FAMILY EQUIVALENCE. LTN + this root
#:              is NOT "PLN-Tree without the chain", and LN + this root is NOT
#:              PLN. The families differ in the latent object and the transform,
#:              not merely in how N is handled: LTN carries ONE joint Gaussian
#:              over tree log-ratio node log-odds; PLN-Tree carries level-wise
#:              ABSOLUTE log-rates with a per-level transition kernel. LN is a
#:              log-ratio transform of the composition; PLN models absolute
#:              per-taxon log-rates whose total is sum_k exp(phi_k), not a free
#:              scalar latent. So this axis says whether N is conditioned on or
#:              modelled WITHIN a family -- it never makes two families into one
#:              factor apart, and no table should pair them that way.
#:              Reaching dm_tree/dm_flat needed the 2026-09-08 loader
#:              fix; before it the key was accepted and silently ignored.
#: Both need a real per-sample depth. The depth-axis stages deliberately read
#: that value from the original cohort catalog, bypassing the main sweep's
#: cMD=100k/HMC=observed override.
#: LADDER EXTENDED 2026-09-23, on request: 1k / 10k / 20k / 50k / 100k / 1M.
#: 20k and 50k are new; the original decade rungs all stay, so the four arms
#: already trained and scored under the old ladder (1k, 10k, 100k, 1M) keep their
#: runs and only 40 cells are new (20k and 50k x 4 families x 5 cohorts). The
#: added rungs put three of the six inside the 20k-100k band where real 16S
#: depths actually sit (HMC median 35.8k) instead of spacing every rung a decade
#: apart.
#:
#: The fixed rungs are off-scale relative to HMC in BOTH directions: 1k is ~1/36
#: of its median depth while 50k/100k/1M are 1.4x/2.8x/28x ABOVE it, i.e.
#: upsampling invented from relative abundances (1M exceeds even HMC's deepest
#: observed row, 8.72M, for all but the deepest samples). On the four cMD cohorts
#: every fixed rung is a heavy downsample (medians 29-43M). The matched controls
#: are source-specific: fixed 100k for cMD and observed retained-taxa counts for
#: HMC. For cMD's observed-depth alternatives, the catalog depth is divided by
#: 1,000 as specified in thesis.tex; the minimum is one read so this remains an
#: actual division rather than the generic rarefaction floor of ten.
ROOT_DEPTH_ARM = [
    ("fixed1k",    1_000,     "empirical", False),
    ("fixed10k",   10_000,    "empirical", False),
    ("fixed20k",   20_000,    "empirical", False),
    ("fixed50k",   50_000,    "empirical", False),
    ("fixed100k",  100_000,   "empirical", False),
    ("fixed1m",    1_000_000, "empirical", False),
    ("real",       None,      "empirical", False),
    ("poisrate",   None,      "poisson",   False),
    ("poisroot",   None,      "empirical", True),
]

#: The pinned cell for --stage rootdepth. glasso(lambda=1) is the specified
#: covariance and reaches LTN/LN through their own key; DTM and DM are conjugate
#: and carry no covariance parameter at all (MODELS[...][1] is None), so cell()
#: skips it for them and they run at their family default.
ROOT_DEPTH_FAMILIES = ("ltn", "ln", "dtm", "dm")


def catalog_count_depth(cohort: str):
    """Return the cohort's depth sentinel without applying sweep overrides."""
    return json.loads((ROOT / COHORT_BASE[cohort]).read_text())["count_depth"]


#: The two Poisson arms are IMPOSSIBLE for pln/plntree, not merely unwise, and
#: the refusals live in the model and the audit rather than here:
#:   poisrate  depth_gen="poisson" -> PLNVAE/PLNTreeVAE raise (a second, competing
#:             depth model on top of the Poisson root they already have)
#:   poisroot  poisson_depth=True  -> preflight_sec331.audit_identity rejects it
#:             (two depth models; for these families the Poisson root IS default)
#: So they take 7 of the 9 arms. The six FIXED rungs are emitted only under
#: --allow-fixed-depth-pln and carry a constant ~0.5*log(2*pi*N) nats/row their
#: Poisson root cannot remove (~6.4 at 100k, growing ~1.15 per 10x depth), so a
#: monotone "worse at higher N" trend across those rungs is partly the arm's
#: construction and not the model. Report it with that caveat, and read the
#: per-row rarefaction stage (--stage rarefy) as the clean version of the axis.
ROOT_DEPTH_PLN_FAMILIES = ("pln", "plntree")

#: The BATCH-WIDE Poisson arm for the PLN family, as a generation-time law
#: (pln.py PLN_DEPTH_LAWS): N ~ Poisson(lambda_b) replaces the total these
#: models drew, and adds no term, so the objective is bit-identical and no N is
#: scored twice. lambda_b is the batch's mean real depth, which IS the
#: closed-form Poisson MLE that the other four families reach by SGD
#: (tests/test_depth_model.py pins lambda_hat == depth[s==b].mean()), so this is
#: the same arm at the same rate, computed directly.
#:
#: The COHORT-WIDE arm (the prose's scalar log-normal Poisson head,
#: phi_0|z ~ N(mu_0(z), sigma_0^2), N|phi_0 ~ Poisson(exp(phi_0))) gets NO cell
#: for either family, for two different reasons:
#:   plntree -- its first layer already IS that head (Z^1 ~ N(mu_1(z),sigma_1^2),
#:              X^1|Z^1 ~ Poisson(exp(Z^1)) == the total N), so its Nreal cell IS
#:              the cohort-wide cell. Label it; do not train a duplicate.
#:   pln     -- it has no scalar head at all. Its total is Poisson(sum_k
#:              exp(phi_nk)), a sum of K rates that also produce the
#:              composition. A scalar head on top would model N twice, and one
#:              REPLACING it gives softmax(phi) with a separate total -- which is
#:              LN + a Poisson head, i.e. the ln_pois family already in the
#:              sweep. So this arm is N/A for PLN by construction, not missing.
ROOT_DEPTH_PLN_LAWS = {"poisrate": "poisson"}
ROOT_DEPTH_PLN_SKIP_ARMS = {"pln": ("poisroot",), "plntree": ("poisroot",)}


def root_depth_matrix(families=ROOT_DEPTH_FAMILIES):
    """Stage: fixed vs real vs two Poisson root counts, at mhattn + glasso1."""
    out = []
    for cohort in COHORT_BASE:
        real_depth = catalog_count_depth(cohort)
        if not isinstance(real_depth, str):
            raise ValueError(
                f"{cohort}: root-count real/Poisson arms need a catalog "
                f"real-depth sentinel, got {real_depth!r}")
        for tag in families:
            # LTN/LN keep GL(lambda=1) through their own key; DM/DTM are
            # conjugate and cell() skips the key for them. The PLN family takes
            # RANK-8 low-rank+diagonal, for three reasons that agree: it is what
            # thesis.tex's root-count paragraph already states for these two; it
            # is what the rarefaction sweep pins, so the two depth axes for this
            # family differ only in HOW N is set; and PLN-Tree has no glasso form
            # at all (chain_cov is a per-level transition kernel), so lowrank is
            # the only shape PLN and PLN-Tree can BOTH carry -- glasso for one
            # and "full" for the other would split the family inside one sweep.
            if tag in ROOT_DEPTH_PLN_FAMILIES:
                cov, lam = "lowrank", None
            else:
                cov, lam = "glasso", 1.0
            for dtag, depth, dgen, pdep in ROOT_DEPTH_ARM:
                if (tag in ROOT_DEPTH_PLN_FAMILIES
                        and dtag in ROOT_DEPTH_PLN_SKIP_ARMS[tag]):
                    continue
                if dtag in ("real", "poisrate", "poisroot"):
                    cd = real_depth
                    frac = 0.001 if COHORT_GROUP[cohort] == "cmd" else None
                    floor = 1 if frac is not None else None
                else:
                    cd = depth
                    frac = None
                    floor = None
                if tag in ROOT_DEPTH_PLN_FAMILIES and dtag in ROOT_DEPTH_PLN_LAWS:
                    dgen, pdep = ROOT_DEPTH_PLN_LAWS[dtag], False
                out.append(cell(cohort, tag, psi_cov=cov, glasso_lambda=lam,
                                uz=REF_UZ, count_depth=cd, depth_gen=dgen,
                                poisson_depth=pdep, rarefy_frac=frac,
                                min_rarefied_depth=floor,
                                tag_extra=f"N{dtag}",
                                axis="D/root-count"))
    return out


#: The depth axis for the families that MODEL N (--stage rarefy). PLN and
#: PLN-Tree cannot take ROOT_DEPTH_ARM's fixed rungs at all -- cell() raises,
#: because a constant N is a point mass and their Poisson root has to match it,
#: so the resulting ladder measures the arm rather than the model. Per-row
#: rarefaction is the version that asks the same question legitimately: scale
#: each row's OWN depth, so the depth DISTRIBUTION moves down while keeping its
#: shape (tree.rarefy_depth; the CV is preserved and N stays over-dispersed).
#:
#: frac=1.0 IS the main-matrix real-depth cell, so it is the in-sweep control and
#: is emitted here too -- under its own name, into this stage's run root, so the
#: reference is trained under identical settings to the rungs rather than being
#: read across sweeps.
#:
#: The rungs are RELATIVE, so the same fraction means different absolute depths
#: per cohort (cMD median ~30M, HMC ~36k -- three orders apart). That is the
#: point of a per-row axis, but it means a cross-cohort read of one rung is a
#: read of "10% of this cohort's own effort", not of a common N.
RAREFY_ARM = [
    ("full",   1.0),
    ("10pct",  0.1),
    ("1pct",   0.01),
    ("01pct",  0.001),
]

#: Both members of the PLN class, and nothing else by default: these are the two
#: families the root-count sweep had to skip. Pass --families to add the four
#: conditioning families, which makes the rarefaction axis comparable across all
#: six (they are legal here -- a rarefied depth is still a real per-row depth).
RAREFY_FAMILIES = ("pln", "plntree")


def rarefy_matrix(families=RAREFY_FAMILIES):
    """Stage: per-row rarefaction, the depth axis PLN/PLN-Tree can take."""
    out = []
    for cohort in COHORT_BASE:
        real_depth = catalog_count_depth(cohort)
        if not isinstance(real_depth, str):
            raise ValueError(
                f"{cohort}: PLN rarefaction needs a catalog real-depth "
                f"sentinel, got {real_depth!r}")
        for tag in families:
            for rtag, frac in RAREFY_ARM:
                out.append(cell(cohort, tag, uz=REF_UZ, count_depth=real_depth,
                                rarefy_frac=frac, tag_extra=f"raref{rtag}",
                                axis="D/rarefaction"))
    return out


def main_matrix():
    """Axes A (output covariance) and B (batch-effect decoder), crossed with the
    six likelihood families (axis C), as one OFAT design per cohort."""
    out = []
    for cohort in COHORT_BASE:
        for tag in GAUSSIAN_COMPOSITION:
            for _cov_tag, psi_cov, lam in COV_ARM:            # axis A
                if psi_cov == "glasso" and tag in NO_GLASSO:
                    continue     # a transition kernel has no glasso form
                out.append(cell(cohort, tag, psi_cov=psi_cov, glasso_lambda=lam,
                                axis="A/output-covariance"))
            conditioner_cov, conditioner_lam = CONDITIONER_COV[tag]
            for uz in UZ_ARM:                                 # axis B
                if uz == REF_UZ:
                    continue
                out.append(cell(cohort, tag, psi_cov=conditioner_cov,
                                glasso_lambda=conditioner_lam, uz=uz,
                                axis="B/batch-effect-decoder"))
        # The Poisson-start ablation of LN/LTN: one reference cell each, read
        # against this cohort's own ltn/ln reference. Needs real per-sample
        # depths -- with a fixed count_depth every row carries the same N.
        if (isinstance(base_config(cohort)["count_depth"], str)
                and not _poisson_root_default):
            # Redundant under the Poisson-root default: every ltn/ln cell
            # already carries the head, so these would duplicate the reference
            # cell. The conditioned-on-N contrast lives in the root-count
            # ablation's real-depth arm instead.
            for tag in POISSON_START:
                out.append(cell(cohort, tag, axis="C/depth-modelling (ablation)"))
        for tag in CONJUGATE:
            out.append(cell(cohort, tag, axis="C/likelihood-family (reference)"))
            for uz in UZ_ARM:                                 # axis B
                if uz == REF_UZ:
                    continue
                out.append(cell(cohort, tag, uz=uz, axis="B/batch-effect-decoder"))
            # free_bits anchor: the setting CLAUDE.md documents as what actually
            # batch-corrects u for the conjugate family, which measure 3 reads
            # out directly. Kept OUT of axis B so that axis stays a clean
            # one-factor sweep, and reported alongside it.
            out.append(cell(cohort, tag, free_bits=0.25, tag_extra="fb025",
                            axis="C/free_bits anchor"))
    return out


def conditioner_rerun_matrix(families=GAUSSIAN_COMPOSITION):
    """Corrected axis-B cells that are absent from the original rank-8 run.

    The mhattn reference cells already exist in axis A at GL(lambda=1) for
    LN/LTN/PLN and full covariance for PLN-Tree.  Emit only the other five maps
    so this repair can write into the existing run root without retraining or
    overwriting those references.
    """
    out = []
    for cohort in COHORT_BASE:
        for tag in families:
            cov, lam = CONDITIONER_COV[tag]
            for uz in UZ_ARM:
                if uz == REF_UZ:
                    continue
                out.append(cell(cohort, tag, psi_cov=cov, glasso_lambda=lam,
                                uz=uz, axis="B/batch-effect-decoder (GL1 repair)"))
    return out


def depth_matrix(picks: dict):
    """Stage D: the winning cell of each likelihood family, at every choice of N.

    ``picks`` maps (cohort, model_tag) -> the kwargs of the winning cell.
    """
    out = []
    for (cohort, tag), kw in sorted(picks.items()):
        for dtag, depth, dgen in DEPTH_ARM:
            base = json.loads((ROOT / COHORT_BASE[cohort]).read_text())
            real_depth = base["count_depth"]
            if dtag in ("real", "poisson"):
                cd = real_depth
                if not isinstance(cd, str):
                    continue      # cohort has no real per-sample depth to use
            else:
                cd = depth
            out.append(cell(cohort, tag, count_depth=cd, depth_gen=dgen,
                            tag_extra=f"N{dtag}", axis="D/depth", **kw))
    return out


def write(cells, dry_run: bool, out_root: Path = None):
    by_group: dict[str, list] = {}
    for name, cfg in cells:
        cohort = cfg["out_dir"].split("/")[2]
        by_group.setdefault(COHORT_GROUP[cohort], []).append((name, cfg))
    for group, items in sorted(by_group.items()):
        d = (ROOT / out_root if out_root else OUT_ROOT) / group
        if not dry_run:
            d.mkdir(parents=True, exist_ok=True)
        for name, cfg in items:
            if dry_run:
                print(f"  {group}/{name}.json")
            else:
                (d / f"{name}.json").write_text(json.dumps(cfg, indent=2) + "\n")
        # relative_to() RAISES on a path outside the repo, which would kill the
        # generator halfway through writing (after cmd/, before hmc/) over a
        # progress line. --out-root legitimately takes an absolute path.
        try:
            shown = d.relative_to(ROOT)
        except ValueError:
            shown = d
        print(f"{group}: {len(items)} configs" + ("" if dry_run else f" -> {shown}"))
    return sum(len(v) for v in by_group.values())


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage",
                   choices=("main", "conditioner", "depth", "rootdepth", "rarefy"),
                   default="main")
    p.add_argument("--families", default="",
                   help="comma-separated model tags to keep (e.g. pln,plntree). "
                        "Empty = the whole matrix.")
    p.add_argument("--picks", type=Path,
                   help="outputs/sec331/_promoted.json from sec331_scoreboard.py "
                        "--promote (required for --stage depth)")
    p.add_argument("--count-depth", default=None,
                   help="override every cohort's count_depth (e.g. 100000 for "
                        "the fixed-depth re-run, or 'n_reads'). The rootdepth "
                        "and rarefy stages set their own and ignore this.")
    p.add_argument("--poisson-root-default", action="store_true",
                   help="give LN/LTN/DM/DTM the log-normal Poisson root. Needs "
                        "--count-depth n_reads: a fixed depth is a point mass.")
    p.add_argument("--no-poisson-root-default", action="store_true",
                   help="do NOT give LN/LTN/DM/DTM the log-normal Poisson root "
                        "by default (i.e. condition on N, the pre-2026-09-23 "
                        "behaviour). The rootdepth ablation is unaffected.")
    p.add_argument("--allow-fixed-depth-pln", action="store_true",
                   help="permit a FIXED count_depth for pln/pln_tree. Off by "
                        "default: they model N, so a constant N is a point mass "
                        "their Poisson root pays a fixed penalty against.")
    p.add_argument("--list", action="store_true", help="dry run")
    p.add_argument("--run-root", default=None,
                   help="out_dir prefix for the generated runs (default "
                        "outputs/sec331). Set this for a re-sweep so it does "
                        "not overwrite trained runs whose config names it "
                        "reuses.")
    p.add_argument("--out-root", type=Path, default=None,
                   help="write configs here instead of configs/treevae/sec331. "
                        "Use a separate root for a re-sweep of one family: "
                        "gold.sbatch globs *.json, so dropping new configs into "
                        "the existing directory would re-arm the whole array "
                        "(and a stale duplicate there is the silent-disaster "
                        "case CLAUDE.md documents).")
    args = p.parse_args()

    global _run_root, _depth_override, _allow_fixed_depth_pln
    global _poisson_root_default
    if args.count_depth is not None:
        cd = args.count_depth
        _depth_override = cd if not cd.lstrip("-").isdigit() else int(cd)
    _allow_fixed_depth_pln = bool(args.allow_fixed_depth_pln)
    _poisson_root_default = (bool(args.poisson_root_default)
                             and not args.no_poisson_root_default)
    if args.run_root:
        _run_root = args.run_root.rstrip("/")
    families = [f.strip() for f in args.families.split(",") if f.strip()]
    if args.stage == "main":
        cells = filter_families(main_matrix(), families)
    elif args.stage == "conditioner":
        requested = families or list(GAUSSIAN_COMPOSITION)
        unknown = set(requested) - set(GAUSSIAN_COMPOSITION)
        if unknown:
            raise SystemExit(
                "--stage conditioner only applies to Gaussian families; "
                f"unsupported: {sorted(unknown)}")
        cells = conditioner_rerun_matrix(requested)
    elif args.stage == "rootdepth":
        cells = root_depth_matrix(families or ROOT_DEPTH_FAMILIES)
    elif args.stage == "rarefy":
        cells = rarefy_matrix(families or RAREFY_FAMILIES)
    else:
        if not args.picks or not args.picks.exists():
            raise SystemExit("--stage depth needs --picks "
                             "outputs/sec331/_promoted.json "
                             "(run experiments/sec331_scoreboard.py --promote first)")
        raw = json.loads(args.picks.read_text())
        picks = {(r["cohort"], r["model_tag"]): r["cell_kwargs"] for r in raw["picks"]}
        cells = depth_matrix(picks)

    n = write(cells, args.list, args.out_root)
    print(f"\ntotal: {n} configs  (stage={args.stage})")
    if not args.list:
        # Counted, not hardcoded: the matrix has changed size before (290 -> 285
        # when PLN-Tree lost its glasso arms and the Poisson-start ablation
        # arrived), and a submit line that lags the matrix silently skips its
        # tail. The sbatch --array headers must be kept in step with these.
        n_cmd = sum(1 for _n, c in cells if COHORT_GROUP[c["out_dir"].split("/")[2]] == "cmd")
        print(f"submit cMD with:\n"
              f"  THROTTLE=16 ./experiments/submit_chunked.sh "
              f"experiments/sec331_cmd.sbatch {n_cmd} 100 190\n"
              "submit HMC with:\n"
              "  sbatch experiments/sec331_hmc.sbatch")


if __name__ == "__main__":
    main()
