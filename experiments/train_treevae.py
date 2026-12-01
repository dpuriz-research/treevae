#!/usr/bin/env python
"""
train_treevae.py — Train the TreeRatioVAE.

Usage:
    python experiments/train_treevae.py --config configs/treevae/default.json
    python experiments/train_treevae.py --config configs/treevae/default.json \
        --epochs 5 --subsample 2000          # quick smoke run

Saves to <out_dir>/:
    model.pt, best_model.pt   — final / best-val checkpoints (+ config & tree)
    training_history.csv      — per-epoch train/val loss, recon, kl
    z_latents.parquet         — posterior means for all samples
    tree_artifacts.pt         — left_mask, parent_mask, node_order, taxa
    holdout_split.json        — only with cfg["holdout"]: the train/test split

cfg["holdout"] = {"test_frac": f, "seed": s} holds out a batch-stratified
fraction f of every study (treevae.holdout). The model is built from and trained
on the remaining rows only -- the early-stopping validation split is taken from
those -- and the checkpoint records the test rows so every scorer evaluates on
them alone. cfg["train_seed"] (default cfg["seed"]) seeds the model init, the
validation split and minibatch order; cfg["seed"] keeps seeding the data
(count resampling), so replicates that vary train_seed share one bundle.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset, random_split

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from treevae import load_bundle, LOSS_MODES   # noqa: E402
from treevae.loader import (TREE_CLS, FLAT_CLS, build_vae, covariate,   # noqa: E402
                            is_unconditional)
from treevae.holdout import (bundle_split, holdout_spec, split_meta,   # noqa: E402
                             training_bundle)
from treevae.logging_utils import setup_logging, log_context, Timer, stamp_fig, stamp_df            # noqa: E402


_BETA_SCHEDULES = ("linear", "constant", "sigmoid", "cyclical", "log_ladder", "anneal_down")


def ladder_end(cfg: dict) -> int:
    """Last epoch of the log_ladder ramp (0 for every other schedule).

    log_ladder: linear 0 -> min(1, beta) over kl_warmup epochs, then beta is
    multiplied by 10 every ``beta_ladder_epochs_per_decade`` epochs (default
    100) until it reaches cfg['beta']. Early stopping only starts after it."""
    sched = cfg.get("beta_schedule", "linear")
    per_decade = int(cfg.get("beta_ladder_epochs_per_decade", 100))
    if sched == "anneal_down":
        drop = np.log10(float(cfg["beta_start"]) / float(cfg["beta"]))
        return int(cfg["beta_hold_epochs"]) + int(np.ceil(max(0.0, drop) * per_decade))
    if sched in ("linear", "sigmoid") and cfg.get("select_after_warmup"):
        # opt-in: no checkpoint selection / early stopping before beta reaches its target
        return max(1, int(cfg.get("kl_warmup", 20)))
    if sched == "cyclical" and cfg.get("beta_cycles"):
        # opt-in: a finite number of cycles, then beta holds at its target
        return int(cfg["beta_cycles"]) * max(1, int(cfg.get("beta_cycle_length", cfg.get("kl_warmup", 20))))
    if sched != "log_ladder":
        return 0
    warmup = max(1, int(cfg.get("kl_warmup", 20)))
    return warmup + int(np.ceil(max(0.0, np.log10(float(cfg["beta"]))) * per_decade))


def beta_at_epoch(epoch: int, cfg: dict) -> float:
    """Return the training-only KL weight for one 1-indexed epoch.

    ``linear`` is the historical behaviour and remains the default, so existing
    configs are bit-for-bit unchanged. Validation is always scored at the final
    ``cfg['beta']``; otherwise a short-warmup run could win merely because it was
    judged under a weaker objective.

    The cyclical schedule linearly ramps from zero then stays at its final beta
    for the rest of every cycle. ``beta_cycle_ramp_fraction=.5`` therefore means
    half a cycle ramping and half at the full KL weight.
    """
    target = float(cfg["beta"])
    schedule = cfg.get("beta_schedule", "linear")
    warmup = max(1, int(cfg.get("kl_warmup", 20)))
    if schedule == "constant":
        return target
    if schedule == "linear":
        return target * min(1.0, epoch / warmup)
    if schedule == "sigmoid":
        # Normalise the logistic so beta(0)=0 and beta(warmup)=target exactly.
        progress = min(1.0, epoch / warmup)
        logistic = lambda x: 1.0 / (1.0 + np.exp(-12.0 * (x - .5)))
        return target * (logistic(progress) - logistic(0.0)) / (logistic(1.0) - logistic(0.0))
    if schedule == "cyclical":
        cycle = max(1, int(cfg.get("beta_cycle_length", warmup)))
        ramp_fraction = float(cfg.get("beta_cycle_ramp_fraction", .5))
        if not 0 < ramp_fraction <= 1:
            raise ValueError("beta_cycle_ramp_fraction must lie in (0, 1]")
        ramp = max(1, int(round(cycle * ramp_fraction)))
        if cfg.get("beta_cycles") and epoch > int(cfg["beta_cycles"]) * cycle:
            return target                        # opt-in: cycling ends, beta holds
        position = (epoch - 1) % cycle + 1
        return target * min(1.0, position / ramp)
    if schedule == "anneal_down":
        # start extreme: beta_start for beta_hold_epochs, then /10 every
        # beta_ladder_epochs_per_decade epochs down to the target beta
        start, hold = float(cfg["beta_start"]), int(cfg["beta_hold_epochs"])
        if epoch <= hold:
            return start
        per_decade = int(cfg.get("beta_ladder_epochs_per_decade", 100))
        return float(max(target, start / 10.0 ** ((epoch - hold) / per_decade)))
    if schedule == "log_ladder":
        first = min(1.0, target)
        if epoch <= warmup:
            return first * epoch / warmup
        if target <= 1.0:
            return target
        per_decade = int(cfg.get("beta_ladder_epochs_per_decade", 100))
        return float(min(target, 10.0 ** ((epoch - warmup) / per_decade)))
    raise ValueError(f"beta_schedule must be one of {_BETA_SCHEDULES}, got {schedule!r}")


def plot_history(hist, out_path, title):
    """Save a multi-panel training curve (MrVI-style) from per-epoch records.

    Panels: total loss · reconstruction (abund+pres) · KL q(u|x)‖p(u) (+β) ·
    z/u penalty E[‖eps‖²] (the BATCH effect magnitude now that s_n is the batch;
    flat→0 ⇒ the covariate effect collapsed) · optional PLN depth ELBO/prior
    sigma · optional s_n-head accuracy.
    Solid = train, dashed = val, dotted vertical = best-val epoch.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    TR, VA, BE = "#3b75af", "#ef8636", "#3a923a"
    h = pd.DataFrame(hist)
    best_ep = int(h.loc[h.val_loss.idxmin(), "epoch"])
    has_zu = "train_zu_penalty" in h.columns and h["val_zu_penalty"].abs().max() > 0
    has_depth = "train_depth_nll" in h.columns and h["val_depth_nll"].abs().max() > 0
    has_sn = "train_sn_acc" in h.columns and h["val_sn_acc"].abs().max() > 0
    n = 3 + int(has_zu) + int(has_depth) + int(has_sn)
    fig, axs = plt.subplots(1, n, figsize=(4.6 * n, 4.6))

    def tv(ax, col, label, log=False):
        ax.plot(h.epoch, h["train_" + col], color=TR, lw=1.6, label="train")
        ax.plot(h.epoch, h["val_" + col], color=VA, lw=1.6, ls="--", label="val")
        ax.axvline(best_ep, color=BE, ls=":", lw=1.2, label=f"best (ep {best_ep})")
        ax.set_xlabel("epoch"); ax.set_title(label)
        if log:
            ax.set_yscale("log")
        ax.legend(fontsize=8)

    tv(axs[0], "loss", "Total Loss")
    # reconstruction: abundance (left) + presence (twin, much smaller scale)
    axs[1].plot(h.epoch, h.train_recon_abund, color=TR, lw=1.6, label="train abund")
    axs[1].plot(h.epoch, h.val_recon_abund, color=TR, lw=1.6, ls="--", label="val abund")
    axs[1].set_ylabel("recon_abund −log p(x|z,b)", color=TR)
    axb = axs[1].twinx()
    axb.plot(h.epoch, h.train_recon_pres, color=VA, lw=1.2, label="train pres")
    axb.plot(h.epoch, h.val_recon_pres, color=VA, lw=1.2, ls="--", label="val pres")
    axb.set_ylabel("recon_pres (gate BCE)", color=VA)
    axs[1].axvline(best_ep, color=BE, ls=":", lw=1.2)
    axs[1].set_xlabel("epoch"); axs[1].set_title("Reconstruction")
    axs[1].legend(fontsize=7, loc="upper right")
    # KL panel (+ kl_subj if present, + beta warmup scaled to the KL axis)
    axs[2].plot(h.epoch, h.train_kl, color=TR, lw=1.6, label="train")
    axs[2].plot(h.epoch, h.val_kl, color=VA, lw=1.6, ls="--", label="val")
    if "val_kl_subj" in h.columns and h.val_kl_subj.abs().max() > 0:
        axs[2].plot(h.epoch, h.val_kl_subj, color="#8c564b", lw=1.2,
                    label="kl_subj (subject RE)")
    if "val_kl_z" in h.columns and h.val_kl_z.abs().max() > 0:
        axs[2].plot(h.epoch, h.val_kl_z, color="#d62728", lw=1.2, label="kl_z (eps prior)")
    if "val_kl_eps" in h.columns and h.val_kl_eps.abs().max() > 0:
        axs[2].plot(h.epoch, h.val_kl_eps, color="#17becf", lw=1.2, label="kl_eps (psi residual)")
    if "val_kl_batch_re" in h.columns and h.val_kl_batch_re.abs().max() > 0:
        axs[2].plot(h.epoch, h.val_kl_batch_re, color="#9467bd", lw=1.2,
                    label="kl_r (latent batch RE)")
    # 95th percentile, not max: an early encoder/prior mismatch can
    # spike val_kl an order of magnitude above its converged value for just the
    # first epoch or two -- .max() would lock the scale onto that one-off
    # transient, plateauing the beta line far above the actually-informative
    # steady-state KL and squashing it into an unreadable sliver at the bottom
    # of the axis. The percentile is robust to that handful of outlier points
    # while still matching .max() closely when there's no such spike.
    scale = float(np.percentile(h.val_kl, 95)) / max(float(h.beta.max()), 1e-9)
    axs[2].plot(h.epoch, h.beta * scale, color="#888", ls=":", lw=1, label="β (scaled)")
    axs[2].axvline(best_ep, color=BE, ls=":", lw=1.2)
    axs[2].set_xlabel("epoch"); axs[2].set_title("KL  q(u|x) ‖ p(u)"); axs[2].legend(fontsize=8)
    if has_zu:
        tv(axs[3], "zu_penalty", "z/u Penalty  E[‖eps‖²]  (eps=z−z_base, the BATCH effect)")
        if "val_zu_prior" in h.columns and h.val_zu_prior.abs().max() > 0:
            fixed = bool(np.isclose(h.val_zu_prior.std(), 0.0))
            kind = "fixed" if fixed else "learned"
            axs[3].plot(h.epoch, h.val_zu_prior, color="#888", ls="--", lw=1.1,
                        label=f"{kind} prior  Σexp(2·pz_scale)")
            axs[3].legend(fontsize=8)
            if not fixed:
                axs[3].annotate("CAUTION: learned scale can chase eps→0\n"
                                 "(ratio≈1 does not rule out joint collapse)",
                                 xy=(0.03, 0.03), xycoords="axes fraction", ha="left",
                                 va="bottom", fontsize=7, color="#d62728")
        z0 = float(h["val_zu_penalty"].iloc[-1])
        pr = float(h["val_zu_prior"].iloc[-1]) if "val_zu_prior" in h.columns else float("nan")
        axs[3].annotate(f"final eps²={z0:.2f}\nprior={pr:.2f}  (→prior, not 0)",
                        xy=(0.97, 0.97), xycoords="axes fraction", ha="right", va="top",
                        fontsize=8, bbox=dict(boxstyle="round", fc="w", alpha=.7))
    if has_depth:
        di = 3 + int(has_zu)
        tv(axs[di], "depth_nll", "Depth −ELBO (Poisson-root models)")
        axd = axs[di].twinx()
        axd.plot(h.epoch, h.val_depth_sigma, color="#9467bd", lw=1.2,
                 label="val prior σ₀")
        axd.set_ylabel("prior σ₀", color="#9467bd")
        axd.legend(fontsize=8, loc="lower right")
    if has_sn:
        # supervised s_n-head accuracy: how predictable the BATCH is from eps —
        # rising = a significant, learned covariate effect.
        sni = 3 + int(has_zu) + int(has_depth)
        axs[sni].plot(h.epoch, h.train_sn_acc, color=TR, lw=1.6, label="train acc")
        axs[sni].plot(h.epoch, h.val_sn_acc, color=VA, lw=1.6, ls="--", label="val acc")
        axs[sni].axvline(best_ep, color=BE, ls=":", lw=1.2)
        axs[sni].set_ylim(0, 1); axs[sni].set_xlabel("epoch")
        axs[sni].set_title("s_n head acc (batch predictability from eps)")
        axs[sni].annotate(f"final val acc={float(h['val_sn_acc'].iloc[-1]):.2f}",
                          xy=(0.97, 0.03), xycoords="axes fraction", ha="right",
                          va="bottom", fontsize=8,
                          bbox=dict(boxstyle="round", fc="w", alpha=.7))
        axs[sni].legend(fontsize=8)
    fig.suptitle(title, fontsize=13); fig.tight_layout(rect=[0, 0, 1, 0.96])
    stamp_fig(fig); fig.savefig(out_path, dpi=120); plt.close(fig)


class _ShuffleBatches:
    """A batch_sampler over precomputed index-batches; reshuffles batch ORDER each
    epoch (when shuffle=True) while keeping each batch's membership intact — used
    for sample_mode='moe', where a batch must hold all of an individual's samples
    together so the per-subject shared draw / 1/T_n reweight see the full group."""

    def __init__(self, batches, shuffle=False, seed=0):
        self.batches = batches
        self.shuffle = shuffle
        self.g = torch.Generator().manual_seed(seed)

    def __iter__(self):
        order = (torch.randperm(len(self.batches), generator=self.g).tolist()
                 if self.shuffle else range(len(self.batches)))
        for i in order:
            yield self.batches[i]

    def __len__(self):
        return len(self.batches)


def make_moe_loaders(ds, batch_size, val_frac, seed):
    """Subject-level train/val split + subject-grouped batches for MoE training.

    Splits by SUBJECT (not by sample) so an individual's repeated samples never
    straddle the train/val boundary, then greedily packs whole subjects into
    batches of ≈``batch_size`` (a subject is never split across batches, so the
    in-batch T_n equals the subject's true sample count). Returns
    (train_dl, val_dl, n_train_samples).
    """
    base = ds.dataset if isinstance(ds, Subset) else ds
    pos_subj = (base.subj[torch.as_tensor(ds.indices)] if isinstance(ds, Subset)
                else base.subj).tolist()
    groups: dict = {}
    for pos, sj in enumerate(pos_subj):
        groups.setdefault(sj, []).append(pos)

    rng = np.random.default_rng(seed)
    subjects = list(groups)
    rng.shuffle(subjects)
    n_val = max(1, int(len(subjects) * val_frac))
    val_subj, train_subj = subjects[:n_val], subjects[n_val:]

    def pack(subj_list):
        batches, cur = [], []
        for sj in subj_list:
            pts = groups[sj]
            if cur and len(cur) + len(pts) > batch_size:
                batches.append(cur); cur = []
            cur += pts
            if len(cur) >= batch_size:
                batches.append(cur); cur = []
        if cur:
            batches.append(cur)
        return batches

    train_batches, val_batches = pack(train_subj), pack(val_subj)
    n_train = sum(len(b) for b in train_batches)
    train_dl = DataLoader(ds, batch_sampler=_ShuffleBatches(train_batches, True, seed))
    val_dl   = DataLoader(ds, batch_sampler=_ShuffleBatches(val_batches, False))
    return train_dl, val_dl, n_train


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--model", choices=["tree", "flat", "dm_tree", "dm_flat",
                                        "ltn_cov", "ln_cov"],
                   default=None,
                   help="override cfg['model']: tree=TreeRatioVAE (LTN), flat=FlatVAE "
                        "(logistic-normal), dm_tree=Dirichlet-tree multinomial (DTM), "
                        "dm_flat=Dirichlet-multinomial (DM), "
                        "ltn_cov=LTN with explicit node covariance, and "
                        "ln_cov=tree-free LN with explicit covariance")
    p.add_argument("--loss-mode", choices=list(LOSS_MODES), default=None,
                   help="override cfg['loss_mode']: 'elbo' uses beta on kl_u only "
                        "with beta_scope='u'; 'elbo_mrvi' adds kl_z_weight*kl_z, the MrVI penalty on the "
                        "covariate residual eps = z - u")
    p.add_argument("--uz-type",
                   choices=["film", "linear", "mlp", "attention", "xattn1", "mhattn"],
                   default=None,
                   help="override cfg['uz_type']: the u->z BATCH conditioner. "
                        "Default xattn1 (single-head cross-attention); mhattn is the "
                        "multi-head + self-attention variant.")
    p.add_argument("--enc-cond", choices=["cov", "none"], default=None,
                   help="override cfg['enc_cond']: 'cov' (default, MrVI-faithful) "
                        "FiLM-conditions the encoder on the batch so u is "
                        "batch-corrected; 'none' gives a covariate-free encoder.")
    p.add_argument("--unconditional", dest="unconditional", action="store_true",
                   help="set cfg['unconditional_sn']=true: no covariate conditioning "
                        "anywhere (no u->z module, level-1 encoder and gate)")
    p.add_argument("--sample-mode", choices=["iid", "moe", "mixed"], default=None,
                   help="override cfg['sample_mode']: 'iid' (default; each sample "
                        "independent), 'moe' (longitudinal mixture-of-experts — one "
                        "shared latent draw per subject_id, recon reweighted 1/T_n) "
                        "or 'mixed' (mixed-effects — per-subject random intercept r_n "
                        "added to z, KL(q(r)||N(0,tau^2)) amortised over N). "
                        "'moe'/'mixed' use a subject-level split + grouped batches.")
    p.add_argument("--no-zero-inflation", dest="no_zero_inflation", action="store_true",
                   help="set cfg['zero_inflated']=false: drop the per-taxon "
                        "zero-inflation gate (zeros come from cross-sample "
                        "heterogeneity + finite-depth count sampling only)")
    p.add_argument("--zu-prior-scale", type=float, default=None,
                   help="override cfg['zu_prior_scale']: log-scale of the eps prior "
                        "N(0, exp(scale)) (mrvi default 0.0 i.e. std=1)")
    p.add_argument("--learn-zu-prior-scale", action="store_true", default=None,
                   help="override cfg['learn_zu_prior_scale']: learn pz_scale "
                        "empirical-Bayes style (mrvi default False — opt-in only; "
                        "can let eps and the prior collapse to 0 together)")
    p.add_argument("--kl-z-weight", type=float, default=None,
                   help="override cfg['kl_z_weight']: multiplier on kl_z on top of "
                        "beta (loss_mode='elbo_mrvi' only; default 1.0 = exactly "
                        "MrVI's own formula)")
    p.add_argument("--latent-batch-re-mode", choices=["none", "amortized"], default=None,
                   help="override cfg['latent_batch_re_mode']: optional matched "
                        "q(r|x,u,b)/p(r|u,b) stochastic latent batch effect")
    p.add_argument("--epochs", type=int, default=None, help="override config")
    p.add_argument("--subsample", type=int, default=None,
                   help="train on a random N-sample subset; overrides "
                        "cfg['subsample'] (smoke runs, and the fixed-N sweeps)")
    p.add_argument("--out-dir", default=None, help="override config out_dir")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def ood_keep_mask(cfg: dict, bundle: dict, root: Path, log) -> np.ndarray:
    """MrVI Eq.(6) admissibility filter over the TRAINING rows.

    ``cfg["ood_filter"]`` is a dict::

        {"reference_run": "<dir with best_model.pt>",   # whose u defines the
         "quantile": 0.05, "n_components": 2, "n_folds": 5}

    A row is kept when its batch-corrected latent is admissible under its OWN
    batch's fitted u-density -- i.e. within-batch outliers are dropped.  u comes
    from a REFERENCE checkpoint rather than the model being trained, because the
    score needs a latent and the latent needs a trained model; this is the
    two-stage resolution of that circularity, and it keeps the filter identical
    across every arm that names the same reference run.

    u is recomputed from the reference model against THIS bundle rather than
    read from the reference run's z_latents.parquet, so row alignment cannot
    silently drift if the cohort spec differs.
    """
    from treevae.loader import build_model
    from treevae.ood import admissible_own_batch, DEFAULT_COMPONENTS, DEFAULT_QUANTILE

    spec = cfg["ood_filter"]
    ref = Path(spec["reference_run"])
    ckpt_path = ref if ref.is_absolute() else root / ref
    ckpt = torch.load(ckpt_path / "best_model.pt", map_location="cpu",
                      weights_only=False)
    ref_model = build_model(ckpt, bundle)
    ref_model.eval()

    ds_full = bundle["dataset"]
    b_all = covariate(bundle)
    us = []
    with torch.no_grad():
        for lo in range(0, len(ds_full), 512):
            hi = min(lo + 512, len(ds_full))
            counts = ds_full.counts[lo:hi].float()
            s = b_all[lo:hi]
            us.append(ref_model.encode_u(counts, s).cpu().numpy())
    u = np.concatenate(us, 0)

    keep = admissible_own_batch(
        u, b_all.cpu().numpy(), int(bundle["n_batches"]),
        quantile=float(spec.get("quantile", DEFAULT_QUANTILE)),
        n_components=int(spec.get("n_components", DEFAULT_COMPONENTS)),
        n_folds=spec.get("n_folds", 5),
        seed=int(cfg.get("seed", 0)))
    log.info(f"ood_filter: kept {int(keep.sum())}/{len(keep)} rows "
             f"({100 * keep.mean():.1f}%) admissible under their own batch "
             f"(reference={spec['reference_run']}, "
             f"quantile={spec.get('quantile', DEFAULT_QUANTILE)})")
    return keep


def main():
    args = parse_args()
    cfg  = json.loads(Path(args.config).read_text())
    cfg.setdefault("beta_scope", "u")
    # Long-running restoration workers load their task list once. Respect
    # the author's later scope reduction before starting each new child fit.
    scope_file = ROOT / 'outputs/thesis_completion_20261110/scope_policy.json'
    if scope_file.exists():
        excluded = json.loads(scope_file.read_text()).get('excluded_runs', {})
        if cfg.get('out_dir') in excluded:
            print('SCOPE-SKIP:', cfg['out_dir'], excluded[cfg['out_dir']], flush=True)
            return
    if args.model is not None:
        cfg["model"] = args.model
    if args.loss_mode is not None:
        cfg["loss_mode"] = args.loss_mode
    if args.uz_type is not None:
        cfg["uz_type"] = args.uz_type
    if args.enc_cond is not None:
        cfg["enc_cond"] = args.enc_cond
    if args.unconditional:
        cfg["unconditional_sn"] = True
    if args.sample_mode is not None:
        cfg["sample_mode"] = args.sample_mode
    if args.no_zero_inflation:
        cfg["zero_inflated"] = False
    if args.zu_prior_scale is not None:
        cfg["zu_prior_scale"] = args.zu_prior_scale
    if args.learn_zu_prior_scale is not None:
        cfg["learn_zu_prior_scale"] = args.learn_zu_prior_scale
    if args.kl_z_weight is not None:
        cfg["kl_z_weight"] = args.kl_z_weight
    if args.latent_batch_re_mode is not None:
        cfg["latent_batch_re_mode"] = args.latent_batch_re_mode
    if args.subsample is not None:
        cfg["subsample"] = args.subsample
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.out_dir is not None:
        cfg["out_dir"] = args.out_dir
    device  = torch.device(args.device)
    out_dir = ROOT / cfg["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    log, logfile = setup_logging("train_" + Path(cfg["out_dir"]).name)
    log_context(log, config=cfg, args=vars(args))
    log.info(f"config file: {args.config}  device: {device}  out_dir: {out_dir}")
    log.info(f"loss_mode: {cfg.get('loss_mode', 'elbo')}  "
             f"s_n = {cfg.get('batch_col', 'study_name')} (batch)  "
             f"unconditional_sn={cfg.get('unconditional_sn', False)}")

    # ── data + tree (dispatched on cfg['loader']: 'cmd' or 'hmc') ─────────────
    with Timer(log, "load data + tree"):
        bundle = load_bundle(cfg, ROOT)
    # Held-out test split (treevae.holdout). The model is BUILT from and
    # trained on train_bundle -- the training rows plus per-batch tables
    # recomputed from them -- so no test row reaches the fit, the VampPrior
    # init, a gate table or the generation depth pool. bundle stays the full
    # cohort for the z_latents table at the end.
    holdout = holdout_spec(cfg)
    train_bundle, holdout_meta = bundle, None
    if holdout is not None:
        if cfg.get("ood_filter"):
            raise ValueError("holdout + ood_filter is not supported: the filter "
                             "scores every row of the cohort, test rows included")
        tr_idx, te_idx, ids = bundle_split(bundle, holdout)
        holdout_meta = split_meta(bundle, holdout, tr_idx, te_idx, ids)
        train_bundle = training_bundle(bundle, tr_idx)
        log.info(f"holdout: test_frac={holdout['test_frac']} seed={holdout['seed']} "
                 f"-> {len(tr_idx)} train / {len(te_idx)} test rows, stratified "
                 f"over {bundle['n_batches']} batches (min test rows per batch "
                 f"{min(holdout_meta['n_test_per_batch'])}); test rows are never "
                 "seen in training")
    train_seed = int(cfg.get("train_seed", cfg["seed"]))
    if "train_seed" in cfg:
        # Only when named: legacy runs keep the RNG state load_bundle left,
        # so they stay bit-identical.
        torch.manual_seed(train_seed)
        np.random.seed(train_seed)
    ds = train_bundle["dataset"]
    # cfg['subsample'] caps the TRAINING set only -- evaluation/scoring still
    # builds the full cohort, so a fixed-N sweep compares models on equal
    # training data against the same real distribution. Seeded off train_seed
    # (= cfg['seed'] unless named), so every model in such a sweep sees the
    # IDENTICAL 1000 rows.
    # MrVI's OOD admissibility filter (Eq. 6), applied BEFORE any subsample cap
    # so the two compose: filter first, then cap what survives.
    if cfg.get("ood_filter"):
        with Timer(log, "ood admissibility filter"):
            keep = ood_keep_mask(cfg, bundle, ROOT, log)
        ds = Subset(ds, np.flatnonzero(keep).tolist())

    subsample = cfg.get("subsample")
    if subsample:
        g   = torch.Generator().manual_seed(train_seed)
        idx = torch.randperm(len(ds), generator=g)[: int(subsample)]
        ds  = Subset(ds, idx.tolist())
        log.info(f"subsampled to {len(ds)} of {len(train_bundle['dataset'])} samples "
                 f"(cfg['subsample']={subsample})")

    sample_mode = cfg.get("sample_mode", "iid")
    if sample_mode in ("moe", "mixed"):
        # longitudinal modes: subject-level split (an individual's samples never
        # straddle train/val) + subject-grouped batches. moe shares one latent draw
        # per individual (model.moe_shared_u); mixed adds a per-subject random
        # intercept (model.add_subject_re). Both need samples grouped by subject.
        train_dl, val_dl, n_train = make_moe_loaders(
            ds, cfg["batch_size"], cfg["val_frac"], train_seed)
        n_val = len(ds) - n_train
        log.info(f"sample_mode={sample_mode}: subject-level split + subject-grouped "
                 f"batches ({len(train_dl)} train / {len(val_dl)} val batches)")
    else:
        n_val   = int(len(ds) * cfg["val_frac"])
        n_train = len(ds) - n_val
        g       = torch.Generator().manual_seed(train_seed)
        train_ds, val_ds = random_split(ds, [n_train, n_val], generator=g)
        train_dl = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True)
        val_dl   = DataLoader(val_ds,   batch_size=cfg["batch_size"])
    log.info(f"split: train={n_train}  val={n_val}  sample_mode={sample_mode}  "
             f"(K={bundle['K']} taxa, {bundle['n_batches']} batches = s_n levels; "
             f"{bundle.get('n_labels', 1)} phenotype levels, metadata only)")

    # ── model ────────────────────────────────────────────────────────────────
    # Every model has exactly one covariate, s_n = the batch (see src/treevae/
    # model.py). Construction goes through treevae.loader.build_vae so training
    # and checkpoint reload can never drift apart.
    model_type = cfg.get("model", "tree")
    if model_type in TREE_CLS or model_type in FLAT_CLS:
        model = build_vae(model_type, cfg, train_bundle,
                          n_subjects=bundle.get("n_subjects", 0)).to(device)
        # Warm-start TreeRatioVAE's neural psi head: dec_psi's BIAS
        # (not weight) <- empirical mean psi, so the decoder starts at "predict
        # the population's true split log-odds regardless of z" and only has to
        # learn deviations from there, instead of starting at 0 and needing to
        # travel the whole distance via a gradient (d NLL/d psi = N*sigma(psi)-y)
        # that vanishes exactly as it approaches an extreme target. Weight stays
        # at its normal small-random init -- only the DC offset is warm-started.
        # psi_dist="dirichlet" replaces dec_psi with dec_ab (a,b concentration
        # heads, see model.py's TreeRatioVAE) -- there is no dec_psi to warm-
        # start there, and no direct analog (a,b are concentrations, not
        # log-odds, so "bias <- empirical mean psi" doesn't translate). Skip
        # cleanly rather than let this crash on a missing attribute; DTM
        # (model_type="dm_tree") never did this warm-start either, so there is
        # no established recipe to mirror for a Beta-parameter head.
        if (model_type == "tree" and cfg.get("psi_bias_empirical_init", True)
                and getattr(model, "psi_dist", "legacy") != "dirichlet"):
            from treevae.tree import empirical_psi as _emp_psi
            with torch.no_grad():
                _cnt = torch.stack([ds[i][0] for i in range(len(ds))]).float().to(device)
                # The model masks include any configured tip-label shuffle.
                # Warm-start in that tree's coordinates, not the bundle's
                # original phylogenetic coordinates.
                _psi = _emp_psi(_cnt, model.left_mask, model.parent_mask)
                if getattr(model, "no_decoder", False):
                    # Decoder-free (treevae.nodec): psi = z, so the same warm
                    # start goes where z starts -- the fitted prior's mean and
                    # the encoder's posterior-mean offset.
                    model.enc_mu.bias.data.copy_(_psi.mean(0))
                    if getattr(model, "u_prior", None) is not None and hasattr(model.u_prior, "loc"):
                        model.u_prior.loc.data.copy_(_psi.mean(0).expand_as(model.u_prior.loc))
                else:
                    model.dec_psi.bias.data.copy_(_psi.mean(0))
            _b = _psi.mean(0)
            log.info(f"TreeRatioVAE: {'prior/encoder mean' if getattr(model, 'no_decoder', False) else 'dec_psi.bias'}"
                     f" <- empirical mean psi (std={float(_b.std()):.2f}, "
                     f"|bias|>4 frac={float((_b.abs()>4).float().mean()):.3f})")
    else:
        raise ValueError(f"cfg['model']={model_type!r} not in train_treevae "
                         f"({sorted(TREE_CLS) + sorted(FLAT_CLS)}); "
                         "use train_mbgan.py for MB-GAN")
    n_params = sum(p.numel() for p in model.parameters())
    log.info(f"model: {model_type}  loss_mode={model.loss_mode}"
             + (f" (kl_z_weight={model.kl_z_weight})"
                if model.loss_mode == "elbo_mrvi" else "")
             + f"  s_n/{cfg.get('batch_col','study_name')} "
               f"({model.n_levels} levels)  "
               f"uz_type={model.uz_type}  enc_cond={model.enc_cond}  "
               f"latent_batch_re={getattr(model, 'latent_batch_re_mode', 'none')}  "
               f"params={n_params:,}  latent_dim={cfg.get('latent_dim', '-')}  "
               f"hidden={cfg.get('hidden', '-')}  sample_mode={sample_mode}  "
               f"zero_inflated={cfg.get('zero_inflated', True)}  "
               f"zi_mode={cfg.get('zi_mode', 'per_sample')}  "
               f"zi_gate_source={cfg.get('zi_gate_source', 'batch')}  "
               f"zi_objective={cfg.get('zi_objective', 'legacy_presence')}")

    opt   = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=cfg["epochs"], eta_min=cfg["lr"] * 0.1)

    def run_epoch(dl, train: bool, beta: float):
        model.train(train)
        tot = {"loss": 0.0, "recon": 0.0, "recon_abund": 0.0, "recon_pres": 0.0,
               "kl": 0.0, "kl_subj": 0.0, "kl_z": 0.0, "kl_eps": 0.0,
               "kl_batch_re": 0.0, "batch_re_sqnorm": 0.0,
               "zu_penalty": 0.0, "zu_prior": 0.0, "sn_ce": 0.0, "sn_acc": 0.0,
               "u_adv_ce": 0.0, "u_adv_acc": 0.0,
               "depth_nll": 0.0, "depth_recon": 0.0, "depth_kl": 0.0,
               "depth_sigma": 0.0}
        n   = 0
        # b IS the modelled covariate s_n; the phenotype column travels in the
        # bundle/metadata for evaluation but never reaches the model.
        for counts, _props, b, _pheno, subj in dl:
            counts, s = counts.to(device), b.to(device)
            subj = subj.to(device)
            loss, diag = model.elbo(counts, s, beta=beta, n_train=n_train,
                                    subj=subj)
            if train:
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            bs = counts.shape[0]
            for k in tot:
                # Optional diagnostics may be absent; default missing keys to 0.
                tot[k] += float(diag.get(k, 0.0)) * bs
            n += bs
        return {k: v / n for k, v in tot.items()}

    # ── training loop ────────────────────────────────────────────────────────
    hist, best_val, best_state, bad, best_epoch = [], float("inf"), None, 0, 0
    schedule = cfg.get("beta_schedule", "linear")
    if schedule not in _BETA_SCHEDULES:
        raise ValueError(f"beta_schedule must be one of {_BETA_SCHEDULES}, got {schedule!r}")
    log.info(f"training up to {cfg['epochs']} epochs (patience {cfg['patience']}, "
             f"beta_schedule {schedule}, kl_warmup {cfg['kl_warmup']}, lr {cfg['lr']})")
    ramp_end = ladder_end(cfg)   # 0 unless log_ladder: no selection before the target beta
    for ep in range(1, cfg["epochs"] + 1):
        beta = beta_at_epoch(ep, cfg)
        if cfg.get("eta_kl_anneal"):           # LTN residual KL weight, w0 -> 1
            w0, n_anneal = cfg["eta_kl_anneal"]
            model.eta_kl_weight = 1.0 + (float(w0) - 1.0) * max(0.0, 1.0 - (ep - 1) / float(n_anneal))
        t0   = time.time()
        tr   = run_epoch(train_dl, True, beta)
        with torch.no_grad():
            va = run_epoch(val_dl, False, cfg["beta"])
        sched.step()
        hist.append(dict(epoch=ep, beta=beta, dt=time.time() - t0,
                         **{f"train_{k}": v for k, v in tr.items()},
                         **{f"val_{k}": v for k, v in va.items()}))
        improved = ep >= ramp_end and va["loss"] < best_val - 1e-4
        if ep % 10 == 0 or ep == 1 or improved:
            depth_msg = (f"depth {va['depth_nll']:.3f} "
                         f"sigma0 {va['depth_sigma']:.4g}  "
                         if hasattr(model, "total") else "")
            log.info(f"ep {ep:4d}/{cfg['epochs']}  beta {beta:.2f}  "
                     f"train_loss {tr['loss']:.3f}  val_loss {va['loss']:.3f}  "
                     f"abund {va['recon_abund']:.3f}  pres {va['recon_pres']:.3f}  "
                     f"kl {va['kl']:.3f}  eps2 {va['zu_penalty']:.3f}  "
                     f"{depth_msg}"
                     f"({hist[-1]['dt']:.1f}s){'  *best' if improved else ''}")
        if improved:
            best_val, best_epoch, bad = va["loss"], ep, 0
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        elif ep >= ramp_end:
            bad += 1
            if bad >= cfg["patience"]:
                log.info(f"early stop at epoch {ep} "
                         f"(no val improvement for {cfg['patience']} epochs; "
                         f"best {best_val:.3f} @ ep {best_epoch})")
                break

    # ── save ─────────────────────────────────────────────────────────────────
    ckpt_meta = dict(config=cfg, model_type=model_type, taxa=bundle["taxa"],
                     node_order=bundle["node_order"], n_nodes=bundle["n_nodes"],
                     K=bundle["K"], n_batches=bundle["n_batches"],
                     # the EFFECTIVE number of covariate levels the model was
                     # built with (1 under unconditional_sn), so the loader
                     # rebuilds the same architecture.
                     n_levels=getattr(model, "n_levels", bundle["n_batches"]),
                     loss_mode=cfg.get("loss_mode", "elbo"),
                     uz_type=cfg.get("uz_type", "xattn1"),
                     latent_batch_re_mode=cfg.get("latent_batch_re_mode", "none"),
                     enc_cond=getattr(model, "enc_cond", "cov"),
                     batch_col=cfg.get("batch_col", "study_name"),
                     sample_mode=sample_mode,
                     n_subjects=bundle.get("n_subjects", 0))
    if holdout_meta is not None:
        ckpt_meta["holdout"] = holdout_meta
        (out_dir / "holdout_split.json").write_text(json.dumps(
            {**{k: v for k, v in holdout_meta.items() if k != "test_idx"},
             "train_seed": train_seed}, indent=2))
    # LEAN outputs (default for holdout runs, cfg["lean_outputs"] overrides):
    # only what the held-out pipeline reads -- best_model.pt, holdout_split.json
    # and training_history.csv. model.pt (final epoch; every scorer loads
    # best_model.pt), tree_artifacts.pt, training_curve.png and the dashboard's
    # z_latents.parquet are skipped: 7 files -> 3 per run and ~70% of the bytes,
    # which matters across 4,250 runs on a quota'd home (2026-10-24).
    lean = bool(cfg.get("lean_outputs", holdout_meta is not None))
    if not lean:
        torch.save({"state_dict": model.state_dict(), **ckpt_meta}, out_dir / "model.pt")
        torch.save({"left_mask": bundle["left_mask"], "parent_mask": bundle["parent_mask"],
                    "node_order": bundle["node_order"], "taxa": bundle["taxa"]},
                   out_dir / "tree_artifacts.pt")
    stamp_df(pd.DataFrame(hist)).to_csv(out_dir / "training_history.csv", index=False)
    if not lean:
        plot_history(hist, out_dir / "training_curve.png",
                     f"{model_type} ({cfg.get('loss_mode','elbo')}/"
                     f"{cfg.get('uz_type','xattn1')}) "
                     f"— best val {best_val:.0f} @ ep{best_epoch}, {len(hist)} epochs")

    # Posterior means for all samples.  Use the same selected checkpoint as
    # diagnostics and generation: ``model.pt`` remains the final-epoch archive,
    # while the dashboard table must describe ``best_model.pt``.  Without this
    # restore the table silently described the final state even when validation
    # selected an earlier checkpoint.
    if best_state is not None:
        model.load_state_dict(best_state)

    # This is a dashboard Latent-tab convenience; generation/scoring uses the
    # checkpoint directly.
    if lean:
        log.info("lean outputs: skipping model.pt, tree_artifacts.pt, "
                 "training_curve.png and z_latents.parquet")
    elif hasattr(model, "encode"):
        model.eval()
        full_dl = DataLoader(bundle["dataset"], batch_size=cfg["batch_size"])
        us, zs = [], []
        with torch.no_grad():
            for counts, _p, b, _pheno, _subj in full_dl:
                counts, s = counts.to(device), b.to(device)
                # For the new matched latent random effect, real-sample z must
                # use q(r|x,u,b)'s mean rather than a fresh/prior p(r|u,b)
                # draw.  This preserves a meaningful, reproducible u-vs-z
                # dashboard comparison; legacy models are unchanged.
                h = model._enc_hidden(counts, s)
                mu = model.enc_mu(h)
                us.append(mu.cpu().numpy())
                # z = u + the covariate residual: the batch-SPECIFIC latent. Both
                # are written so the dashboard's Latent tab can show the
                # batch-corrected (u) and batch-specific (z) spaces side by side
                # without re-running the model.
                zs.append(model._apply_uz(mu, s, h=h, posterior=True).cpu().numpy())
        u = np.concatenate(us, 0)
        z = np.concatenate(zs, 0)
        df = pd.DataFrame(u, columns=[f"u{i}" for i in range(u.shape[1])])
        for i in range(z.shape[1]):
            df[f"z{i}"] = z[:, i]
        df.to_parquet(out_dir / "z_latents.parquet")
        log.info(f"wrote z_latents.parquet (u+z, {u.shape[0]} x {u.shape[1]} each)")
    else:
        log.info(f"{model_type} has no .encode() (no single flat u) -- "
                 "skipping z_latents.parquet.")

    # best_model.pt LAST, and atomically (temp file + rename): gold.sbatch skips
    # any cell whose best_model.pt exists, so it must only ever exist complete,
    # after everything else this run writes. A run killed mid-save (walltime,
    # a full quota) then leaves no checkpoint and is retrained, instead of a
    # truncated one that is skipped and only fails at scoring.
    if best_state is not None:
        tmp = out_dir / "best_model.pt.tmp"
        torch.save({"state_dict": best_state, **ckpt_meta}, tmp)
        os.replace(tmp, out_dir / "best_model.pt")
    log.info(f"saved best_model.pt{'' if lean else ', model.pt, tree_artifacts.pt'}, "
             f"training_history.csv to {out_dir}")

    total_min = sum(h["dt"] for h in hist) / 60.0
    log.info(f"DONE. best val loss {best_val:.4f} @ epoch {best_epoch}; "
             f"{len(hist)} epochs in {total_min:.1f} min. artifacts in {out_dir}. "
             f"log: {logfile}")


if __name__ == "__main__":
    main()
