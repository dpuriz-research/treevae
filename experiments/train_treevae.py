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
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset, random_split

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from treevae import load_bundle, TreeRatioVAE, FlatVAE, TreeDMVAE, FlatDMVAE   # noqa: E402
from treevae.logging_utils import setup_logging, log_context, Timer, stamp_fig, stamp_df            # noqa: E402


def plot_history(hist, out_path, title):
    """Save a multi-panel training curve (MrVI-style) from per-epoch records.

    Panels: total loss · reconstruction (abund+pres) · KL q(u|x)‖p(u) (+kl_re,β) ·
    z/u penalty E[‖z−u‖²] (the s_n effect magnitude; flat→0 ⇒ s_n collapsed).
    Solid = train, dashed = val, dotted vertical = best-val epoch.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    TR, VA, BE = "#3b75af", "#ef8636", "#3a923a"
    h = pd.DataFrame(hist)
    best_ep = int(h.loc[h.val_loss.idxmin(), "epoch"])
    has_zu = "train_zu_penalty" in h.columns and h["val_zu_penalty"].abs().max() > 0
    n = 4 if has_zu else 3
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
    # KL panel (+ kl_re if present, + beta warmup scaled to the KL axis)
    axs[2].plot(h.epoch, h.train_kl, color=TR, lw=1.6, label="train")
    axs[2].plot(h.epoch, h.val_kl, color=VA, lw=1.6, ls="--", label="val")
    if h.val_kl_re.abs().max() > 0:
        axs[2].plot(h.epoch, h.val_kl_re, color="#9467bd", lw=1.2, label="kl_re")
    if "val_kl_z" in h.columns and h.val_kl_z.abs().max() > 0:
        axs[2].plot(h.epoch, h.val_kl_z, color="#d62728", lw=1.2, label="kl_z (eps prior)")
    if "val_kl_eps" in h.columns and h.val_kl_eps.abs().max() > 0:
        axs[2].plot(h.epoch, h.val_kl_eps, color="#17becf", lw=1.2, label="kl_eps (psi residual)")
    scale = float(h.val_kl.max()) / max(float(h.beta.max()), 1e-9)
    axs[2].plot(h.epoch, h.beta * scale, color="#888", ls=":", lw=1, label="β (scaled)")
    axs[2].axvline(best_ep, color=BE, ls=":", lw=1.2)
    axs[2].set_xlabel("epoch"); axs[2].set_title("KL  q(u|x) ‖ p(u)"); axs[2].legend(fontsize=8)
    if has_zu:
        tv(axs[3], "zu_penalty", "z/u Penalty  E[‖eps‖²]  (eps=z−z_base)")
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
    fig.suptitle(title, fontsize=13); fig.tight_layout(rect=[0, 0, 1, 0.96])
    stamp_fig(fig); fig.savefig(out_path, dpi=120); plt.close(fig)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--model", choices=["tree", "flat", "dm_tree", "dm_flat"], default=None,
                   help="override cfg['model']: tree=TreeRatioVAE, flat=FlatVAE, "
                        "dm_tree=Dirichlet-tree-multinomial, dm_flat=Dirichlet-Multinomial")
    p.add_argument("--batch-mode", choices=["fixed", "random_effect"], default=None,
                   help="override cfg['batch_mode']: b_n (batch) conditioner")
    p.add_argument("--uz-type",
                   choices=["film", "linear", "mlp", "attention", "xattn1", "mhattn"],
                   default=None, help="override cfg['uz_type']: s_n (label) conditioner")
    p.add_argument("--enc-cond", choices=["batch", "label"], default=None,
                   help="override cfg['enc_cond']: encoder conditioning. 'batch' "
                        "(legacy) reads b_n; 'label' (MrVI-faithful) FiLMs on s_n "
                        "and never b_n (u batch-free; batch enters only dec/gate)")
    p.add_argument("--zu-prior-scale", type=float, default=None,
                   help="override cfg['zu_prior_scale']: log-scale of the eps prior "
                        "N(0, exp(scale)) (mrvi default 0.0 i.e. std=1)")
    p.add_argument("--learn-zu-prior-scale", action="store_true", default=None,
                   help="override cfg['learn_zu_prior_scale']: learn pz_scale "
                        "empirical-Bayes style (mrvi default False — opt-in only; "
                        "can let eps and the prior collapse to 0 together)")
    p.add_argument("--kl-z-weight", type=float, default=None,
                   help="override cfg['kl_z_weight']: extra multiplier on kl_z on top "
                        "of beta (default 1.0); >1 strengthens the z/u penalty so eps "
                        "reaches its equilibrium with fewer epochs")
    p.add_argument("--epochs", type=int, default=None, help="override config")
    p.add_argument("--subsample", type=int, default=None,
                   help="train on a random N-sample subset (smoke test)")
    p.add_argument("--out-dir", default=None, help="override config out_dir")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args()
    cfg  = json.loads(Path(args.config).read_text())
    if args.model is not None:
        cfg["model"] = args.model
    if args.batch_mode is not None:
        cfg["batch_mode"] = args.batch_mode
    if args.uz_type is not None:
        cfg["uz_type"] = args.uz_type
    if args.enc_cond is not None:
        cfg["enc_cond"] = args.enc_cond
    if args.zu_prior_scale is not None:
        cfg["zu_prior_scale"] = args.zu_prior_scale
    if args.learn_zu_prior_scale is not None:
        cfg["learn_zu_prior_scale"] = args.learn_zu_prior_scale
    if args.kl_z_weight is not None:
        cfg["kl_z_weight"] = args.kl_z_weight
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
    log.info(f"batch_mode: {cfg.get('batch_mode', 'fixed')}")

    # ── data + tree (dispatched on cfg['loader']: 'cmd' or 'hmc') ─────────────
    with Timer(log, "load data + tree"):
        bundle = load_bundle(cfg, ROOT)
    ds = bundle["dataset"]
    if args.subsample:
        g   = torch.Generator().manual_seed(cfg["seed"])
        idx = torch.randperm(len(ds), generator=g)[: args.subsample]
        ds  = Subset(ds, idx.tolist())
        log.info(f"subsampled to {len(ds)} samples")

    n_val   = int(len(ds) * cfg["val_frac"])
    n_train = len(ds) - n_val
    g       = torch.Generator().manual_seed(cfg["seed"])
    train_ds, val_ds = random_split(ds, [n_train, n_val], generator=g)
    train_dl = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True)
    val_dl   = DataLoader(val_ds,   batch_size=cfg["batch_size"])
    log.info(f"split: train={n_train}  val={n_val}  "
             f"(K={bundle['K']} taxa, {bundle['n_batches']} batches, "
             f"{bundle.get('n_labels', 1)} labels)")

    # ── model (cfg['model']: tree | flat | dm_tree | dm_flat) ──────────────────
    model_type = cfg.get("model", "tree")
    tree_cls = {"tree": TreeRatioVAE, "dm_tree": TreeDMVAE}
    flat_cls = {"flat": FlatVAE, "dm_flat": FlatDMVAE}
    common = dict(K=bundle["K"], n_batches=bundle["n_batches"],
                  latent_dim=cfg["latent_dim"], hidden=cfg["hidden"],
                  n_layers=cfg["n_layers"], count_depth=cfg["count_depth"],
                  batch_mode=cfg.get("batch_mode", "fixed"), re_dim=cfg.get("re_dim", 16),
                  n_labels=bundle.get("n_labels", 1),
                  uz_type=cfg.get("uz_type", "film"),
                  zu_prior_scale=cfg.get("zu_prior_scale", 0.0),
                  learn_zu_prior_scale=cfg.get("learn_zu_prior_scale", False),
                  kl_z_weight=cfg.get("kl_z_weight", 1.0))
    # enc_cond ("batch" legacy | "label" MrVI-faithful) only applies to the
    # TreeRatioVAE/FlatVAE encoders, not their DM siblings (dm_tree/dm_flat).
    enc_extra = {"enc_cond": cfg.get("enc_cond", "batch")}
    if model_type in tree_cls:
        model = tree_cls[model_type](
            n_nodes=bundle["n_nodes"], left_mask=bundle["left_mask"],
            parent_mask=bundle["parent_mask"],
            psi_explicit_effects=cfg.get("psi_explicit_effects", False),
            psi_noise_rank=cfg.get("psi_noise_rank", 8),
            **(enc_extra if model_type == "tree" else {}),
            **common).to(device)
    elif model_type in flat_cls:
        model = flat_cls[model_type](
            **(enc_extra if model_type == "flat" else {}), **common).to(device)
    else:
        raise ValueError(f"cfg['model']={model_type!r} not in train_treevae "
                         "('tree'|'flat'|'dm_tree'|'dm_flat'); use train_mbgan.py for MB-GAN")
    n_params = sum(p.numel() for p in model.parameters())
    log.info(f"model: {model_type}  batch_mode={cfg.get('batch_mode','fixed')} (b_n/{cfg.get('batch_col','study_name')})  "
             f"uz_type={cfg.get('uz_type','film')} (s_n/{cfg.get('label_col','disease')})  "
             f"params={n_params:,}  latent_dim={cfg['latent_dim']}  hidden={cfg['hidden']}  "
             f"psi_explicit_effects={cfg.get('psi_explicit_effects', False)}")

    opt   = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=cfg["epochs"], eta_min=cfg["lr"] * 0.1)

    def run_epoch(dl, train: bool, beta: float):
        model.train(train)
        tot = {"loss": 0.0, "recon": 0.0, "recon_abund": 0.0, "recon_pres": 0.0,
               "kl": 0.0, "kl_re": 0.0, "kl_z": 0.0, "kl_eps": 0.0,
               "zu_penalty": 0.0, "zu_prior": 0.0}
        n   = 0
        for counts, _props, b, s in dl:
            counts, b, s = counts.to(device), b.to(device), s.to(device)
            loss, diag = model.elbo(counts, b, s=s, beta=beta, n_train=n_train)
            if train:
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            bs = counts.shape[0]
            for k in tot:
                # DM models (dm_tree/dm_flat) omit the z/u-penalty diagnostics
                # (kl_z, zu_penalty, zu_prior); default missing keys to 0.
                tot[k] += float(diag.get(k, 0.0)) * bs
            n += bs
        return {k: v / n for k, v in tot.items()}

    # ── training loop ────────────────────────────────────────────────────────
    hist, best_val, best_state, bad, best_epoch = [], float("inf"), None, 0, 0
    log.info(f"training up to {cfg['epochs']} epochs (patience {cfg['patience']}, "
             f"kl_warmup {cfg['kl_warmup']}, lr {cfg['lr']})")
    for ep in range(1, cfg["epochs"] + 1):
        beta = cfg["beta"] * min(1.0, ep / max(1, cfg["kl_warmup"]))
        t0   = time.time()
        tr   = run_epoch(train_dl, True, beta)
        with torch.no_grad():
            va = run_epoch(val_dl, False, cfg["beta"])
        sched.step()
        hist.append(dict(epoch=ep, beta=beta, dt=time.time() - t0,
                         **{f"train_{k}": v for k, v in tr.items()},
                         **{f"val_{k}": v for k, v in va.items()}))
        improved = va["loss"] < best_val - 1e-4
        if ep % 10 == 0 or ep == 1 or improved:
            log.info(f"ep {ep:4d}/{cfg['epochs']}  beta {beta:.2f}  "
                     f"train_loss {tr['loss']:.3f}  val_loss {va['loss']:.3f}  "
                     f"abund {va['recon_abund']:.3f}  pres {va['recon_pres']:.3f}  "
                     f"kl {va['kl']:.3f}  kl_re {va['kl_re']:.4f}  "
                     f"({hist[-1]['dt']:.1f}s){'  *best' if improved else ''}")
        if improved:
            best_val, best_epoch, bad = va["loss"], ep, 0
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        else:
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
                     n_labels=bundle.get("n_labels", 1),
                     uz_type=cfg.get("uz_type", "film"),
                     enc_cond=cfg.get("enc_cond", "batch"))
    torch.save({"state_dict": model.state_dict(), **ckpt_meta}, out_dir / "model.pt")
    if best_state is not None:
        torch.save({"state_dict": best_state, **ckpt_meta}, out_dir / "best_model.pt")
    torch.save({"left_mask": bundle["left_mask"], "parent_mask": bundle["parent_mask"],
                "node_order": bundle["node_order"], "taxa": bundle["taxa"]},
               out_dir / "tree_artifacts.pt")
    stamp_df(pd.DataFrame(hist)).to_csv(out_dir / "training_history.csv", index=False)
    plot_history(hist, out_dir / "training_curve.png",
                 f"{model_type} ({cfg.get('batch_mode','fixed')}/{cfg.get('uz_type','film')}) "
                 f"— best val {best_val:.0f} @ ep{best_epoch}, {len(hist)} epochs")
    log.info(f"saved checkpoints (model.pt, best_model.pt), tree_artifacts.pt, "
             f"training_history.csv, training_curve.png to {out_dir}")

    # posterior means for all samples
    model.eval()
    full_dl = DataLoader(bundle["dataset"], batch_size=cfg["batch_size"])
    mus = []
    enc_s = model_type in ("tree", "flat")     # DM encode() takes only (counts, b)
    with torch.no_grad():
        for counts, _p, b, s in full_dl:
            mu, _ = (model.encode(counts.to(device), b.to(device), s.to(device))
                     if enc_s else model.encode(counts.to(device), b.to(device)))
            mus.append(mu.cpu().numpy())
    z = np.concatenate(mus, 0)
    pd.DataFrame(z, columns=[f"z{i}" for i in range(z.shape[1])]).to_parquet(
        out_dir / "z_latents.parquet")
    log.info(f"wrote z_latents.parquet ({z.shape[0]} x {z.shape[1]})")

    total_min = sum(h["dt"] for h in hist) / 60.0
    log.info(f"DONE. best val loss {best_val:.4f} @ epoch {best_epoch}; "
             f"{len(hist)} epochs in {total_min:.1f} min. artifacts in {out_dir}. "
             f"log: {logfile}")


if __name__ == "__main__":
    main()
