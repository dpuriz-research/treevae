#!/usr/bin/env python
"""eval_taxa_covariance.py — test the LTN paper's ACTUAL claim (arXiv 2106.15051):
the Logistic-Tree Normal improves on the Dirichlet-(tree-)Multinomial by capturing
TAXA COVARIANCE, because DTM ties the inter-taxa dependence to only d=K-1 independent
node dispersions while LTN puts a FULL d×d covariance Σ on the node log-odds ψ.

The paper measures this with clr correlation-matrix recovery (Frobenius / spectral /
L1 / L∞ losses), NOT MMD²/diversity — so that's what we score here. For each stored
model we pool batch-conditional generated counts, form the clr taxon×taxon
correlation matrix, and compare it to the real one:

  frobenius (↓)  ||corr_real − corr_gen||_F
  spectral  (↓)  largest singular value of (corr_real − corr_gen)
  L1        (↓)  max column-sum abs deviation
  offdiag_r (↑)  Pearson corr between real & generated OFF-diagonal correlations
                 (how well the taxa-covariance PATTERN is reproduced)

The LTN advantage is expected to show only when the correlated node covariance is
active (psi_explicit_effects=True); a plain VAE-LTN gets cross-taxa correlation only
through the shared low-dim latent z, like the DM.

  python experiments/eval_taxa_covariance.py --top-batches 8 --cap 400
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from treevae import load_bundle, build_model                       # noqa: E402
from treevae.logging_utils import setup_logging, Timer             # noqa: E402
import evaluate_suite as es                                        # noqa: E402

LIKELIHOOD = {"tree": "multinomial", "flat": "multinomial",
              "ltn_cov": "multinomial", "ln_cov": "multinomial",
              "dm_tree": "dm", "mbgan": "adversarial"}
PARAM = {"tree": "neural", "flat": "neural", "ltn_cov": "covariance",
         "ln_cov": "covariance", "dm_tree": "beta-binomial", "mbgan": "gan"}


def clr(counts, pseudo=0.5):
    """Centered-log-ratio of counts with a pseudocount (finite on zeros)."""
    x = np.asarray(counts, float) + pseudo
    lx = np.log(x)
    return lx - lx.mean(1, keepdims=True)


def taxa_corr(counts):
    """(K,K) taxon×taxon Pearson correlation in clr space."""
    return np.corrcoef(clr(counts).T)


def cov_losses(real_c, gen_c):
    cr, cg = taxa_corr(real_c), taxa_corr(gen_c)
    D = cr - cg
    off = ~np.eye(cr.shape[0], dtype=bool)
    return {
        "frobenius (↓)": float(np.linalg.norm(D, "fro")),
        "spectral (↓)":  float(np.linalg.norm(D, 2)),
        "L1 (↓)":        float(np.abs(D).sum(0).max()),
        "offdiag_r (↑)": float(np.corrcoef(cr[off], cg[off])[0, 1]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="cmd")
    ap.add_argument("--K", type=int, default=130)
    ap.add_argument("--top-batches", type=int, default=8)
    ap.add_argument("--cap", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/treevae/taxa_covariance.csv")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    log, logfile = setup_logging("eval_taxa_covariance")
    device = torch.device(args.device)

    runs = ca.discover(args.source, args.K)
    from collections import Counter
    target_nb = Counter(a["_n_batches"] for _, _, a in runs).most_common(1)[0][0]
    ref_ck = next(ck for _, ck, a in runs if a["_n_batches"] == target_nb)
    with Timer(log, "build cohort bundle"):
        bundle = load_bundle(ref_ck["config"], ROOT)
    b = bundle["b_n"].numpy()
    ids, cnts = np.unique(b, return_counts=True)
    batches = [int(x) for x in ids[np.argsort(-cnts)][: args.top_batches]]

    rows = []
    for run_dir, ck, axes in runs:
        if axes["_n_batches"] != bundle["n_batches"]:
            continue
        mt = ck.get("model_type", "tree")
        if LIKELIHOOD.get(mt) not in ("multinomial", "dm"):
            continue
        try:
            model = build_model(ck, bundle, device)
            real_c, gen_c = es.generate_pooled(
                model, bundle, batches, args.cap, np.random.default_rng(args.seed), device)
            loss = cov_losses(real_c, gen_c)
        except Exception as e:  # noqa: BLE001
            log.info(f"  SKIP {axes['run']}: {type(e).__name__}: {e}")
            continue
        rows.append(dict(run=axes["run"], likelihood=LIKELIHOOD.get(mt, mt),
                         param=PARAM.get(mt, "na"),
                         latent=int(ck["config"].get("latent_dim", -1)),
                         psi_prior=("on" if ck["config"].get("psi_explicit_effects")
                                    else "off"),
                         hurdle_gate="on" if ck["config"].get("hurdle_gate", True) else "off",
                         **loss))
        log.info(f"  {axes['run']:44s} frob={loss['frobenius (↓)']:.2f} "
                 f"spec={loss['spectral (↓)']:.2f} offdiag_r={loss['offdiag_r (↑)']:.3f}")

    df = pd.DataFrame(rows)
    (ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(ROOT / args.out, index=False)
    metrics = ["frobenius (↓)", "spectral (↓)", "L1 (↓)", "offdiag_r (↑)"]
    pd.set_option("display.width", 200, "display.max_rows", 100, "display.max_colwidth", 40)
    print("\n=== per-model taxa-covariance recovery (clr corr matrix vs real) ===")
    print(df.sort_values("frobenius (↓)").set_index("run")[
        ["likelihood", "param", "latent", "psi_prior", "hurdle_gate"] + metrics].to_string())
    if df["latent"].nunique() > 1:
        print("\n=== by latent_dim × param (does starving z let the tree win?) ===")
        print(df.groupby(["latent", "likelihood", "param"])[metrics].mean().to_string())
    print("\n=== by likelihood (mean): LTN/flat=multinomial vs DM ===")
    print(df.groupby("likelihood")[metrics].mean().to_string())
    print("\n=== TREE-AWARE (param=tree: LTN, dm_tree) vs NAIVE (param=flat) ===")
    print(df.groupby("param")[metrics].mean().to_string())
    print("\n=== likelihood × param (the clean tree-vs-flat-within-family test) ===")
    print(df.groupby(["likelihood", "param"])[metrics].mean().to_string())
    print("\n=== LTN with vs without the correlated node covariance Σ (psi_prior) ===")
    print(df[df.likelihood == "multinomial"].groupby("psi_prior")[metrics].mean().to_string())
    print(f"\nlog: {logfile}")


if __name__ == "__main__":
    main()
