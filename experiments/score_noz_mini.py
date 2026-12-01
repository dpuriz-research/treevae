#!/usr/bin/env python
"""Score the no-z mini cohorts (experiments/gen_noz_mini_configs.py).

Per run, on the held-out test rows, writes <run>/metrics_noz.json with:
  gen_F / gt_F         the thesis off-diagonal covariance distance (prior /
                       posterior), evaluate_cov_frobenius's exact protocol, with
                       _rel (/ ||off(S_real)||) and the prior's sampling floor
  pooled_gen_F         west5 only: all studies' test rows as ONE population vs
                       generated rows pooled in the same study proportions -- the
                       fair version for a model that does not see the study
  dec_*                where the covariance comes from (Gaussian-residual
                       families): u and the node residual eps drawn from the
                       prior or from the aggregate posterior of the study's
                       TRAINING rows, in all four combinations
  base_*               model-free references on the same rows: zero_cov (right
                       marginals, no covariance: F = ||off(S_real)||), colperm
                       (training rows with each taxon permuted independently),
                       other_study (other studies' training rows), train_rows
                       (the study's own training rows, an empirical generator)
  kl_u / kl_eps        validation KL split at the best epoch

``--collect`` gathers every metrics_noz.json under outputs/noz_mini into
outputs/noz_mini/_summary.csv and prints the seed means.

Usage:
  score_noz_mini.py --runs <run_dir> [<run_dir> ...]
  score_noz_mini.py --list configs/treevae/noz_mini/_all.txt --index $SLURM_ARRAY_TASK_ID
  score_noz_mini.py --collect
"""
import argparse
import json
import sys
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import evaluate_cov_frobenius as ecf  # noqa: E402
from treevae.tree import sample_counts  # noqa: E402

M_DRAWS, CAP, GEN_FLOOR = 30, 500, 200
OUT_ROOT = ROOT / "outputs/noz_mini"


class Log:
    def info(self, m):
        print(m, flush=True)


def to_props(c):
    return (c / c.sum(-1, keepdim=True)).numpy()


def residual_of(model):
    for a in ("psi_residual", "logit_residual", "psi_cov", "phi_residual"):
        r = getattr(model, a, None)
        if r is not None and hasattr(r, "posterior"):
            return r
    return None


@torch.no_grad()
def decode(model, u, b, eps=None):
    n = u.shape[0]
    s = torch.full((n,), int(b), dtype=torch.long)
    z = model._apply_uz(u, s, sample=True)
    props = (model._gated_props(z, s, True, eps=eps) if eps is not None
             else model._gated_props(z, s, True))
    props = model._tail(props)
    return to_props(sample_counts(props, depth=model._resolve_depth(n=n, batch_id=int(b), z=z, s=s)))


@torch.no_grad()
def q_draw(model, counts, s, idx):
    idx = torch.as_tensor(idx)
    h = model._enc_hidden(counts[idx], s[idx])
    mu, logvar, fac = model._posterior(h)
    u = model._reparam_q(mu, logvar, fac)
    res = residual_of(model)
    eps = None
    if res is not None:
        em, el = res.posterior(h)
        eps = res.sample(em, el)
    return u, eps


def baselines(P, s, test, batches, rng):
    out = {k: [] for k in ("zero_cov", "colperm", "other_study", "train_rows")}
    for b in batches:
        real, tr = P[(s == b) & test], P[(s == b) & ~test]
        f = lambda g: ecf.cov_terms(real, g, floor=False)["offdiag"]
        out["zero_cov"].append(ecf.offdiag_fro(ecf._centred_cov(real)[0]))
        cp = np.stack([rng.permutation(tr[:, k]) for k in range(tr.shape[1])], 1)
        out["colperm"].append(f(cp / np.clip(cp.sum(1, keepdims=True), 1e-12, None)))
        if len(batches) > 1:
            out["other_study"].append(f(P[(s != b) & ~test & np.isin(s, batches)]))
        out["train_rows"].append(f(tr))
    res = {f"base_{k}": float(np.mean(v)) for k, v in out.items() if v}
    if len(batches) > 1:
        keep = np.isin(s, batches)
        real, tr = P[keep & test], P[keep & ~test]
        cp = np.stack([rng.permutation(tr[:, k]) for k in range(tr.shape[1])], 1)
        cp = cp / np.clip(cp.sum(1, keepdims=True), 1e-12, None)
        res["pooled_base_zero_cov"] = ecf.offdiag_fro(ecf._centred_cov(real)[0])
        res["pooled_base_colperm"] = ecf.cov_terms(real, cp, floor=False)["offdiag"]
        res["pooled_base_train_rows"] = ecf.cov_terms(real, tr, floor=False)["offdiag"]
    return res


def score(run_dir: Path, cache) -> dict:
    args = SimpleNamespace(tail_temp=1.0, tail_cutoff=0.01, min_batch_n=15,
                           require_holdout=True)
    model, bundle, batches, mtype, cfg, test = ecf.load_run(run_dir, cache, args, Log())
    counts, s_t = bundle["dataset"].counts, bundle["dataset"].b_n
    s = s_t.numpy()
    P = to_props(counts)
    rng = np.random.default_rng(0)
    rec = {"run": run_dir.name, "run_dir": str(run_dir.relative_to(ROOT)), "model": mtype,
           "cohort_arm": run_dir.parent.name, "seed": int(cfg["holdout"]["seed"]),
           "cell": run_dir.name.split("_", 2)[2], "n_batches": len(batches),
           "unconditional": bool(cfg.get("unconditional_sn"))}

    post = ecf.summarise(ecf.posterior_terms(model, bundle, batches, M_DRAWS, CAP, test))
    pri = ecf.summarise(ecf.prior_terms(model, bundle, batches, GEN_FLOOR, test))
    rec.update({"gt_F": post["gt_cov_offdiag"], "gt_F_rel": post["gt_cov_offdiag_rel"],
                "gen_F": pri["gen_cov_offdiag"], "gen_F_rel": pri["gen_cov_offdiag_rel"],
                "gen_F_floor": pri["gen_cov_offdiag_floor"]})

    torch.manual_seed(1)
    if len(batches) > 1:
        real, gen = [], []
        for b in batches:
            ix = (s == b) & test
            real.append(P[ix])
            gen.append(decode(model, model.sample_u_prior(2 * int(ix.sum()), "cpu"), b))
        t = ecf.cov_terms(np.concatenate(real), np.concatenate(gen), floor=True)
        rec.update({"pooled_gen_F": t["offdiag"], "pooled_gen_F_rel": t["offdiag_rel"],
                    "pooled_gen_F_floor": t["offdiag_floor"]})

    has_eps = residual_of(model) is not None and mtype in ("tree", "flat", "pln")
    reg = {k: [] for k in ("pu_peps", "qu_peps", "pu_qeps", "qu_qeps")}
    torch.manual_seed(2)
    for b in batches:
        real = P[(s == b) & test]
        n = max(len(real), GEN_FLOOR)
        tr_b = np.flatnonzero((s == b) & ~test)
        f = lambda g: ecf.cov_terms(real, g, floor=False)["offdiag"]
        u0 = model.sample_u_prior(n, "cpu")
        uq, eq = q_draw(model, counts, s_t, rng.choice(tr_b, n, replace=True))
        reg["pu_peps"].append(f(decode(model, u0, b)))
        reg["qu_peps"].append(f(decode(model, uq, b)))
        if has_eps:
            reg["pu_qeps"].append(f(decode(model, u0, b, eps=eq)))
            reg["qu_qeps"].append(f(decode(model, uq, b, eps=eq)))
    rec.update({f"dec_{k}": (float(np.mean(v)) if v else float("nan")) for k, v in reg.items()})

    rec.update(baselines(P, s, test, batches, np.random.default_rng(0)))

    hist = pd.read_csv(run_dir / "training_history.csv")
    best = hist.loc[hist["val_loss"].idxmin()]
    rec.update({"kl_u": float(best["val_kl"]), "kl_eps": float(best.get("val_kl_eps", 0.0)),
                "best_epoch": int(best["epoch"]), "n_epochs": int(len(hist))})
    return rec


def collect():
    rows = [json.loads(p.read_text()) for p in sorted(OUT_ROOT.glob("s*/*/*/metrics_noz.json"))]
    if not rows:
        print("no metrics_noz.json yet")
        return
    df = pd.DataFrame(rows)
    df.to_csv(OUT_ROOT / "_summary.csv", index=False)
    cols = ["gen_F", "gen_F_rel", "gt_F", "pooled_gen_F", "dec_pu_peps", "dec_qu_peps",
            "dec_pu_qeps", "dec_qu_qeps", "kl_u", "kl_eps"]
    g = df.groupby(["cohort_arm", "cell"])
    mean = g[cols].mean()
    mean["n_seeds"] = g.size()
    base_cols = [c for c in df.columns if c.startswith("base_") or c.startswith("pooled_base_")]
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(mean.round(4).to_string())
    print(df.groupby("cohort_arm")[base_cols + ["gen_F_floor"]].mean().round(4).to_string())
    sd = g[["gen_F", "gt_F", "pooled_gen_F"]].std()
    sd.to_csv(OUT_ROOT / "_summary_sd.csv")
    mean.to_csv(OUT_ROOT / "_summary_mean.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--list")
    ap.add_argument("--index", type=int)
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(int(__import__("os").environ.get("SLURM_CPUS_PER_TASK", 4)))
    if a.collect:
        collect()
        return
    runs = [ROOT / r for r in a.runs]
    if a.list:
        cfgs = [l.strip() for l in (ROOT / a.list).read_text().splitlines() if l.strip()]
        if a.index is not None:
            cfgs = [cfgs[a.index]]
        runs += [ROOT / json.loads((ROOT / c).read_text())["out_dir"] for c in cfgs]
    cache = OrderedDict()
    for r in runs:
        out = r / "metrics_noz.json"
        if out.exists() and not a.overwrite:
            print(f"skip {r} (scored)")
            continue
        if not (r / "best_model.pt").exists():
            print(f"skip {r} (not trained)")
            continue
        rec = score(r, cache)
        out.write_text(json.dumps(rec, indent=1))
        print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
