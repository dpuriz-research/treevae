#!/usr/bin/env python
"""
disease_real_vs_gen.py — real vs generated, stratified by disease AND study.

The model is conditioned on study batch only (NOT disease), so disease-specific
generation is done by VAMP: seed the generator with the REAL disease-D samples of
a study and decode conditioned on that same study's batch.  The
generated samples therefore share the disease subpopulation's latent distribution
and the study's batch effect, giving a faithful real-vs-gen comparison per cell.

Disease membership is by INCLUSION on tokens of the `disease` column (split on
';'), so "IBD;perianal_fistula" counts for IBD, "CAD;T2D" for both CAD and T2D.

For each disease, across every study with >= --min-cell real samples of it:
  * alpha diversity (richness / Shannon), real vs generated  (boxes per study)
  * beta: mean Bray-Curtis real-real vs real-gen, per study   (bars)
  * per-taxon mean-abundance & prevalence agreement, real vs gen (pooled scatter)

Outputs to <run>/disease_real_vs_gen/:
  <disease>.png           one multi-panel figure per disease
  disease_real_vs_gen.csv  per (disease, study) metrics
  disease_taxon_fidelity.csv  per-disease pooled taxon mean/prevalence correlation

Usage:
    python experiments/disease_real_vs_gen.py --run outputs/treevae/default
    python experiments/disease_real_vs_gen.py --run outputs/treevae/default \
        --diseases IBD,T2D,CRC --min-cell 30
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from treevae import load_bundle                              # noqa: E402
from treevae.loader import build_model                       # noqa: E402
from treevae.logging_utils import setup_logging, log_context, stamp_fig, stamp_df # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                              # noqa: E402

REAL_C, GEN_C = "#3b75af", "#ef8636"                          # real=blue, gen=orange


def alpha_diversity(counts):
    c = counts.astype(float)
    tot = c.sum(1, keepdims=True)
    p = np.divide(c, tot, out=np.zeros_like(c), where=tot > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        logp = np.where(p > 0, np.log(p), 0.0)
    richness = (c > 0).sum(1)
    shannon = -(p * logp).sum(1)
    return richness, shannon


def bray_mean(A, B, block=128):
    """Mean Bray-Curtis between rows of A and rows of B (chunked)."""
    A = np.asarray(A, np.float32); B = np.asarray(B, np.float32)
    sa = A.sum(1); sb = B.sum(1)
    tot = 0.0; n = 0
    for i in range(0, len(A), block):
        sl = slice(i, min(i + block, len(A)))
        num = np.abs(A[sl, None, :] - B[None, :, :]).sum(-1)
        den = sa[sl, None] + sb[None, :] + 1e-12
        d = num / den
        tot += d.sum(); n += d.size
    return tot / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out-dir", default=None,
                    help="output dir (default <run>/disease_real_vs_gen)")
    ap.add_argument("--diseases", default=None,
                    help="comma-separated disease tokens; default = auto top tokens")
    ap.add_argument("--min-cell", type=int, default=30,
                    help="min real samples of a disease within a study to evaluate it")
    ap.add_argument("--max-diseases", type=int, default=10)
    ap.add_argument("--min-total", type=int, default=120,
                    help="min total samples for an auto-selected disease token")
    ap.add_argument("--cap", type=int, default=400,
                    help="cap samples per cell for O(n^2) Bray-Curtis")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    run = Path(args.run)
    log, logfile = setup_logging("disease_real_vs_gen")
    log_context(log, args=vars(args))
    ckpt = torch.load(run / "best_model.pt", map_location="cpu", weights_only=False)
    bundle = load_bundle(ckpt["config"], ROOT)
    model = build_model(ckpt, bundle, device="cpu")
    log.info(f"run: {run}  loss_mode: {ckpt['config'].get('loss_mode','elbo')}")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    md = bundle["metadata"].reset_index(drop=True).copy()
    counts_t = bundle["dataset"].counts                       # tensor (N, K)
    props = bundle["dataset"].props.numpy()
    b_n = bundle["b_n"]
    s_n = bundle["dataset"].s_n
    taxa = [t.replace("species:", "") for t in bundle["taxa"]]
    study = md["study_name"].values
    disease_raw = md["disease"].fillna("").values
    # study -> batch_idx (constant within study)
    study_to_b = md.groupby("study_name")["batch_idx"].first().to_dict()

    # ── disease tokens (inclusion) ────────────────────────────────────────────
    tokens = md["disease"].fillna("").str.split(";")
    flat = pd.Series([t for row in tokens for t in row if t and t != "healthy"])
    tok_counts = flat.value_counts()
    if args.diseases:
        disease_list = [d.strip() for d in args.diseases.split(",")]
    else:
        disease_list = tok_counts[tok_counts >= args.min_total].index.tolist()
        disease_list = disease_list[:args.max_diseases]
    print(f"diseases evaluated: {disease_list}")

    out = Path(args.out_dir) if args.out_dir else run / "disease_real_vs_gen"
    out.mkdir(parents=True, exist_ok=True)

    cell_rows, fid_rows = [], []

    for disease in disease_list:
        pos = np.array([disease in d.split(";") for d in disease_raw])
        studies = [s for s in sorted(set(study[pos]))
                   if (pos & (study == s)).sum() >= args.min_cell]
        if not studies:
            print(f"  [{disease}] no study with >= {args.min_cell} samples — skipped")
            continue
        print(f"  [{disease}] {pos.sum()} samples; {len(studies)} qualifying studies")

        pooled_real, pooled_gen = [], []
        per_study = []
        for s in studies:
            cell = pos & (study == s)
            idx = np.where(cell)[0]
            bidx = int(study_to_b[s])
            real_counts = counts_t[idx]
            real_props = props[idx]
            n_gen = len(idx)
            real_s = s_n[idx]
            # VAMP generation: seed with this disease-cell's real samples, decode on study s
            gprops, gcounts = model.generate(
                batch_id=bidx, n=n_gen, mode="vamp",
                vamp_counts=real_counts, vamp_s=b_n[idx], return_counts=True)
            gprops = gprops.numpy(); gcounts = gcounts.numpy()

            r_rich, r_sh = alpha_diversity(real_counts.numpy())
            g_rich, g_sh = alpha_diversity(gcounts)

            # beta: cap for O(n^2)
            if len(idx) > args.cap:
                ci = rng.choice(len(idx), args.cap, replace=False)
            else:
                ci = np.arange(len(idx))
            rr = bray_mean(real_props[ci], real_props[ci])
            rg = bray_mean(real_props[ci], gprops[ci])

            cell_rows.append(dict(
                disease=disease, study=s, n=len(idx),
                rich_real=r_rich.mean(), rich_gen=g_rich.mean(),
                shannon_real=r_sh.mean(), shannon_gen=g_sh.mean(),
                bray_real_real=rr, bray_real_gen=rg))
            per_study.append(dict(study=s, r_rich=r_rich, g_rich=g_rich,
                                  r_sh=r_sh, g_sh=g_sh, rr=rr, rg=rg))
            pooled_real.append(real_props); pooled_gen.append(gprops)

        # pooled taxon fidelity
        PR = np.concatenate(pooled_real); PG = np.concatenate(pooled_gen)
        mean_r = np.corrcoef(PR.mean(0), PG.mean(0))[0, 1]
        prev_r = np.corrcoef((PR > 0).mean(0), (PG > 0).mean(0))[0, 1]
        fid_rows.append(dict(disease=disease, n=len(PR), n_studies=len(studies),
                             taxon_mean_r=mean_r, taxon_prev_r=prev_r))

        # ── figure ───────────────────────────────────────────────────────────
        fig, axs = plt.subplots(2, 2, figsize=(14, 9))
        labs = [d["study"].replace("_", "\n") for d in per_study]
        # (a) richness, (b) shannon  — paired boxes per study
        for ax, key_r, key_g, title in [
                (axs[0, 0], "r_rich", "g_rich", "richness"),
                (axs[0, 1], "r_sh", "g_sh", "Shannon")]:
            pos_t = []
            for i, d in enumerate(per_study):
                bp = ax.boxplot([d[key_r], d[key_g]], positions=[i * 3, i * 3 + 1],
                                widths=.8, patch_artist=True, showfliers=False)
                for patch, c in zip(bp["boxes"], [REAL_C, GEN_C]):
                    patch.set_facecolor(c); patch.set_alpha(.6)
                pos_t.append(i * 3 + .5)
            ax.set_xticks(pos_t); ax.set_xticklabels(labs, fontsize=7)
            ax.set_title(f"{title} — real(blue) vs gen(orange)", fontsize=10)
        # (c) Bray-Curtis real-real vs real-gen per study
        ax = axs[1, 0]
        x = np.arange(len(per_study))
        ax.bar(x - .2, [d["rr"] for d in per_study], .4, color=REAL_C, label="real-real")
        ax.bar(x + .2, [d["rg"] for d in per_study], .4, color=GEN_C, label="real-gen")
        ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=7)
        ax.set_ylabel("mean Bray-Curtis"); ax.legend(fontsize=8)
        ax.set_title("beta: within-real vs real-vs-gen", fontsize=10)
        # (d) per-taxon mean abundance scatter (pooled)
        ax = axs[1, 1]
        mr, mg = PR.mean(0), PG.mean(0)
        ax.scatter(mr + 1e-6, mg + 1e-6, s=12, alpha=.6, color="#555")
        lim = [min(mr.min(), mg.min()) + 1e-6, max(mr.max(), mg.max()) + 1e-6]
        ax.plot(lim, lim, "k--", lw=.8)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("real mean abundance"); ax.set_ylabel("gen mean abundance")
        ax.set_title(f"per-taxon mean (pooled)\nPearson r={mean_r:.3f}  "
                     f"prevalence r={prev_r:.3f}", fontsize=10)
        fig.suptitle(f"{disease} — real vs generated across studies "
                     f"(n={len(PR)}, {len(studies)} studies)", fontsize=13)
        fig.tight_layout()
        safe = disease.replace("/", "_").replace(" ", "_")
        stamp_fig(fig); fig.savefig(out / f"{safe}.png", dpi=120); plt.close(fig)

    cells = pd.DataFrame(cell_rows)
    stamp_df(cells).to_csv(out / "disease_real_vs_gen.csv", index=False)
    fid = pd.DataFrame(fid_rows)
    stamp_df(fid).to_csv(out / "disease_taxon_fidelity.csv", index=False)

    print("\n=== per (disease, study) metrics ===")
    print(cells.to_string(index=False))
    print("\n=== pooled taxon fidelity by disease ===")
    print(fid.to_string(index=False))
    print(f"\nwrote figures + csvs to {out}")


if __name__ == "__main__":
    main()
