#!/usr/bin/env python
"""
train_mbgan.py — Train the MB-GAN baseline (batch-conditional WGAN-GP).

Same data bundle + checkpoint layout as train_treevae.py, so the evaluation
scripts load it identically (model_type='mbgan').  WGAN-GP training: n_critic
critic steps per generator step, gradient penalty λ_gp, Adam(β1=0.5, β2=0.9).

Usage:
    python experiments/train_mbgan.py --config configs/treevae/hmc.json
    python experiments/train_mbgan.py --config configs/treevae/default.json \
        --epochs 5 --subsample 3000 --out-dir outputs/treevae/smoke_mbgan
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from treevae import load_bundle, MBGAN
from treevae.loader import is_unconditional   # noqa: E402
from treevae.logging_utils import setup_logging, log_context, stamp_fig, stamp_df   # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--subsample", type=int, default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args()
    cfg  = json.loads(Path(args.config).read_text())
    cfg["model"] = "mbgan"
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.out_dir is not None:
        cfg["out_dir"] = args.out_dir
    cfg.setdefault("noise_dim", 32)
    cfg.setdefault("emb_dim", 16)
    cfg.setdefault("gp_lambda", 10.0)
    cfg.setdefault("n_critic", 5)
    device  = torch.device(args.device)
    out_dir = ROOT / cfg["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    log, logfile = setup_logging("train_mbgan_" + Path(cfg["out_dir"]).name)
    log_context(log, config=cfg, args=vars(args))
    log.info(f"config file: {args.config}  device: {device}  out_dir: {out_dir}")

    if cfg.get("holdout"):
        # MB-GAN has no encoder, so no scorer can evaluate it on held-out rows;
        # refuse rather than silently train on the test rows.
        raise SystemExit("train_mbgan.py does not implement cfg['holdout']")
    bundle = load_bundle(cfg, ROOT)
    ds = bundle["dataset"]
    # Same contract as train_treevae.py: cfg['subsample'] caps the TRAINING set
    # only, seeded off cfg['seed'] so a fixed-N sweep hands every model the
    # identical rows. The CLI flag overrides the config key.
    if args.subsample is not None:
        cfg["subsample"] = args.subsample
    subsample = cfg.get("subsample")
    if subsample:
        g   = torch.Generator().manual_seed(cfg["seed"])
        idx = torch.randperm(len(ds), generator=g)[: int(subsample)]
        ds  = Subset(ds, idx.tolist())
        print(f"[mbgan] subsampled to {len(ds)} of {len(bundle['dataset'])} samples")
    dl = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=True, drop_last=True)

    uncond = is_unconditional(cfg) or bundle["n_batches"] <= 1
    model = MBGAN(
        K=bundle["K"], n_batches=bundle["n_batches"], unconditional=uncond,
        noise_dim=cfg["noise_dim"], emb_dim=cfg["emb_dim"],
        hidden=cfg["hidden"], n_layers=cfg["n_layers"],
        count_depth=cfg["count_depth"], gp_lambda=cfg["gp_lambda"],
        n_critic=cfg["n_critic"],
        batch_depth_pool=bundle.get("batch_depth_pool"),
        batch_depth_pool_n=bundle.get("batch_depth_pool_n")).to(device)
    print(f"[mbgan] s_n = {cfg.get('batch_col', 'study_name')} "
          f"({model.n_levels} levels{', unconditional' if uncond else ''})")
    print(f"[mbgan] params: {sum(p.numel() for p in model.parameters()):,}")

    optD = torch.optim.Adam(model.D.parameters(), lr=cfg["lr"], betas=(0.5, 0.9))
    optG = torch.optim.Adam(model.G.parameters(), lr=cfg["lr"], betas=(0.5, 0.9))

    hist = []
    for ep in range(1, cfg["epochs"] + 1):
        t0 = time.time()
        model.train()
        agg = {"d_loss": 0.0, "g_loss": 0.0, "w_est": 0.0, "gp": 0.0}
        nb = 0
        step = 0
        # b IS the modelled covariate s_n (the study/batch).
        for _counts, props, b, _pheno, _subj in dl:
            props, s = props.to(device), b.to(device)
            # critic step(s)
            d_loss, diag = model.critic_loss(props, s)
            optD.zero_grad(); d_loss.backward(); optD.step()
            step += 1
            agg["d_loss"] += float(d_loss.detach()); agg["w_est"] += float(diag["w_est"])
            agg["gp"] += float(diag["gp"]); nb += 1
            # generator step every n_critic critic steps
            if step % model.n_critic == 0:
                g_loss = model.generator_loss(s)
                optG.zero_grad(); g_loss.backward(); optG.step()
                agg["g_loss"] += float(g_loss.detach())
        rec = dict(epoch=ep, dt=time.time() - t0,
                   d_loss=agg["d_loss"] / nb, g_loss=agg["g_loss"] / max(1, nb // model.n_critic),
                   w_est=agg["w_est"] / nb, gp=agg["gp"] / nb)
        hist.append(rec)
        if ep % 10 == 0 or ep == 1:
            print(f"  ep {ep:4d}  d_loss {rec['d_loss']:.3f}  g_loss {rec['g_loss']:.3f}  "
                  f"W_est {rec['w_est']:.4f}  gp {rec['gp']:.4f}  ({rec['dt']:.1f}s)")

    ckpt_meta = dict(config=cfg, model_type="mbgan", taxa=bundle["taxa"],
                     node_order=bundle["node_order"], n_nodes=bundle["n_nodes"],
                     K=bundle["K"], n_batches=bundle["n_batches"],
                     n_levels=model.n_levels,
                     batch_col=cfg.get("batch_col", "study_name"))
    torch.save({"state_dict": model.state_dict(), **ckpt_meta}, out_dir / "model.pt")
    torch.save({"state_dict": model.state_dict(), **ckpt_meta}, out_dir / "best_model.pt")
    stamp_df(pd.DataFrame(hist)).to_csv(out_dir / "training_history.csv", index=False)
    print(f"[mbgan] done. saved to {out_dir}")


if __name__ == "__main__":
    main()
