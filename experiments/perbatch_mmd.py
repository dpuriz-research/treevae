#!/usr/bin/env python
"""perbatch_mmd.py — rank runs by PER-BATCH-AVERAGED real-vs-generated MMD².

Unlike evaluate_suite's pooled top-N MMD² (which mixes the largest batches into
one cloud, so big studies dominate and small ones are dropped), this computes a
SEPARATE real-vs-generated RBF MMD² for every batch with > --min-batch-n real
samples, then averages those per-batch MMD²s with EQUAL weight per batch. So each
qualifying study counts once, regardless of size. For each batch it generates as
many synthetic samples as needed (>= the real count, floored at --min-gen) via the
model's VAMP sampler decoded at that batch. CLR features, memory-safe median-
heuristic RBF (the same estimator as dashboard/lib/mmd.py and evaluate_suite).

    python experiments/perbatch_mmd.py --runs dirA,dirB --min-batch-n 50
    # or rank a grid + assemble the gold config:
    python experiments/perbatch_mmd.py --grid-dir <d> --prefix <p> \
        --config-glob '<glob>' --assemble --gold-config <path>
"""
import argparse, glob as globmod, json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from treevae import load_bundle, build_model   # noqa: E402


def _clr(P, eps=1e-6):
    P = np.clip(P, eps, None); L = np.log(P); return L - L.mean(1, keepdims=True)


def _sqd(A, B):
    a2 = np.einsum("ij,ij->i", A, A)[:, None]; b2 = np.einsum("ij,ij->i", B, B)[None, :]
    return np.maximum(a2 + b2 - 2.0 * (A @ B.T), 0.0)


def rbf_mmd2(X, Y):
    Z = np.vstack([X, Y]); d2 = _sqd(Z, Z); pos = d2[d2 > 0]
    g = 1.0 / (float(np.median(pos)) + 1e-12) if pos.size else 1.0
    kxx = np.exp(-g * _sqd(X, X)).mean(); kyy = np.exp(-g * _sqd(Y, Y)).mean()
    kxy = np.exp(-g * _sqd(X, Y)).mean()
    return float(kxx + kyy - 2 * kxy)


def perbatch_avg_mmd2(run_dir, bundle, device, min_batch_n, min_gen, seed):
    ck = torch.load(run_dir / "best_model.pt", map_location=device, weights_only=False)
    if ck["K"] != bundle["K"]:
        raise ValueError(f"{run_dir} K={ck['K']} != cohort K={bundle['K']}")
    model = build_model(ck, bundle, device)
    counts, b_all = bundle["dataset"].counts, bundle["b_n"]
    rng = np.random.default_rng(seed)
    uniq, cnt = np.unique(b_all.numpy(), return_counts=True)
    per = []
    for bid, n in zip(uniq, cnt):
        if n <= min_batch_n:
            continue
        idx = np.where(b_all.numpy() == bid)[0]
        real_c = counts[idx].numpy()
        n_gen = max(int(n), int(min_gen))              # generate as many as necessary
        _, gc = model.generate(int(bid), n_gen, mode="vamp", vamp_counts=counts,
                               vamp_s=b_all, return_counts=True)
        gen_c = gc.cpu().numpy()
        rp = real_c / real_c.sum(1, keepdims=True)
        gp = gen_c / gen_c.sum(1, keepdims=True)
        per.append(rbf_mmd2(_clr(rp), _clr(gp)))
    if not per:
        return dict(avg_mmd2=float("nan"), n_batches=0)
    return dict(avg_mmd2=float(np.mean(per)), n_batches=len(per),
                mmd2_std=float(np.std(per)), mmd2_max=float(np.max(per)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=None, help="comma-separated run dirs")
    ap.add_argument("--grid-dir", default=None); ap.add_argument("--prefix", default=None)
    ap.add_argument("--min-batch-n", type=int, default=50)
    ap.add_argument("--min-gen", type=int, default=500,
                    help="generate at least this many samples per batch")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--config-glob", default=None)
    ap.add_argument("--assemble", action="store_true")
    ap.add_argument("--gold-config", default=None)
    args = ap.parse_args()

    if args.runs:
        runs = [ROOT / r.strip() for r in args.runs.split(",") if r.strip()]
    else:
        gd = Path(args.grid_dir); gd = gd if gd.is_absolute() else ROOT / gd
        runs = sorted(d for d in gd.glob(f"{args.prefix}*") if (d / "best_model.pt").exists())
    if not runs:
        sys.exit("no runs found")

    device = torch.device(args.device)
    ck0 = torch.load(runs[0] / "best_model.pt", map_location=device, weights_only=False)
    bundle = load_bundle(ck0["config"], ROOT)
    print(f"[perbatch] cohort K={bundle['K']} batches={bundle['n_batches']}; "
          f"batches with >{args.min_batch_n} samples counted equally")

    rows = []
    for rd in runs:
        r = perbatch_avg_mmd2(rd, bundle, device, args.min_batch_n, args.min_gen, args.seed)
        rows.append(dict(run=rd.name, **r))
        print(f"  {rd.name:42s} avg_mmd2={r['avg_mmd2']:.5f}  (n_batches={r['n_batches']})")
    df = pd.DataFrame(rows).sort_values("avg_mmd2").reset_index(drop=True)
    print(f"\n=== {len(df)} runs ranked by PER-BATCH-AVERAGED MMD2 (lower=better) ===")
    print(df.to_string(index=False))
    winner = df.iloc[0]["run"]
    print(f"\nWINNER by avg_mmd2: {winner}")

    if args.assemble:
        if not (args.config_glob and args.gold_config):
            sys.exit("--assemble needs --config-glob and --gold-config")
        cmap = {Path(json.load(open(f))["out_dir"]).name: f
                for f in globmod.glob(args.config_glob)}
        src = cmap.get(winner)
        if not src:
            sys.exit(f"no source config for winner {winner}")
        cfg = json.load(open(src))
        cfg["_comment_gold"] = (f"GOLD by PER-BATCH-AVERAGED MMD2 (winner {winner}; "
            f"uz_type={cfg.get('uz_type')}, loss_mode={cfg.get('loss_mode','elbo')}). "
            f"avg_mmd2={df.iloc[0]['avg_mmd2']:.5f} over {int(df.iloc[0]['n_batches'])} batches.")
        gold = ROOT / args.gold_config if not Path(args.gold_config).is_absolute() else Path(args.gold_config)
        json.dump(cfg, open(gold, "w"), indent=2)
        print(f"\nassembled gold config -> {gold}")


if __name__ == "__main__":
    main()
