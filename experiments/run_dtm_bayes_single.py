#!/usr/bin/env python
"""Single-population DTM (src/treevae/dtm_bayes.py) on ONE healthy-cohort study,
on the same data, split and scorer as run_ltn_gibbs_single.py: the like-for-like
comparison for the Polya-Gamma Gibbs LTN.

Fits the exact per-node maximum likelihood and two Metropolis chains for the
Bayesian version (R-hat across them); scores generation and reconstruction of the
Bayesian posterior (and generation of the MLE plug-in) on the held-out rows.

    python experiments/run_dtm_bayes_single.py --study MehtaRS_2018
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'experiments')]
from treevae import dtm_bayes as D  # noqa: E402
from treevae import ltn_gibbs as G  # noqa: E402
import run_ltn_gibbs_single as R  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--study', required=True); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--iters', type=int, default=6000); ap.add_argument('--burn', type=int, default=2000)
    ap.add_argument('--thin', type=int, default=4); ap.add_argument('--out-root', default='outputs/dtm_bayes_single')
    ap.add_argument('--model', default='dtm', choices=['dtm', 'dm'])
    a = ap.parse_args()
    C, test, left, parent, cfg = R.load(a.study, a.seed)
    if a.model == 'dm':
        return run_dm(a, C, test)
    Y, YL = G.node_counts(C[~test], left, parent)
    t = time.time(); mle = D.fit_mle(Y, YL); t_mle = time.time() - t
    t = time.time(); chains = np.stack([D.fit_bayes(Y, YL, a.iters, a.burn, a.thin, seed=c) for c in range(2)]); t_b = time.time() - t
    r_th, r_tau = R.rhat(chains[..., 0]), R.rhat(chains[..., 1])
    draws = chains.reshape(-1, *chains.shape[2:])
    rng = np.random.default_rng(R.SEED)
    P = C / C.sum(1, keepdims=True); idx = np.flatnonzero(test); real = P[idx]; depth = float(C[0].sum())
    n = max(len(idx), R.GEN)
    g = D.generate(draws, n, depth, left, parent, rng)
    gm = D.generate(mle[None], n, depth, left, parent, rng)
    ridx = idx if len(idx) <= R.POST_CAP else np.sort(rng.choice(idx, R.POST_CAP, replace=False))
    Yt, YLt = G.node_counts(C[ridx], left, parent)
    reps = [D.reconstruct(draws[j], Yt, YLt, depth, left, parent, rng) for j in rng.choice(len(draws), R.POST_DRAWS, replace=False)]
    reps = np.stack([x / x.sum(1, keepdims=True) for x in reps])
    res = dict(study=a.study, seed=a.seed, model='DTM (single population, Bayesian)', n_train=int((~test).sum()),
               n_test=int(test.sum()), p=int(Y.shape[1]), seconds_mle=t_mle, seconds_bayes=t_b,
               rhat_logit_theta_max=float(r_th.max()), rhat_log_tau_max=float(r_tau.max()),
               rhat_share_over_1_1=float(((r_th > 1.1) | (r_tau > 1.1)).mean()),
               median_tau=float(np.median(np.exp(draws[..., 1]))),
               gen=R.score_generation(real, g / g.sum(1, keepdims=True)),
               gen_mle=R.score_generation(real, gm / gm.sum(1, keepdims=True)),
               recon=R.score_recon(P[ridx], reps), vae=R.vae_scores(a.study, a.seed),
               training_rows_reference=R.training_reference(real, P[~test]))
    out = ROOT / a.out_root / f's{a.seed}' / a.study; out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'draws.npz', chains=chains.astype(np.float32), mle=mle)
    (out / 'scores.json').write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps({k: res[k] for k in ('study', 'rhat_logit_theta_max', 'rhat_log_tau_max', 'gen', 'gen_mle', 'recon')}, indent=1))


def run_dm(a, C, test):
    """The flat single-population DM: same data, split, scorer and outputs as the DTM."""
    X = C[~test]
    t = time.time(); mle = D.dm_fit_mle(X); t_mle = time.time() - t
    t = time.time(); chains = np.stack([D.dm_fit_bayes(X, a.iters, a.burn, a.thin, seed=c, init=mle) for c in range(2)]); t_b = time.time() - t
    r = R.rhat(np.log(chains))
    draws = chains.reshape(-1, chains.shape[-1])
    rng = np.random.default_rng(R.SEED)
    P = C / C.sum(1, keepdims=True); idx = np.flatnonzero(test); real = P[idx]; depth = float(C[0].sum())
    n = max(len(idx), R.GEN)
    g = D.dm_generate(draws, n, depth, rng); gm = D.dm_generate(mle[None], n, depth, rng)
    ridx = idx if len(idx) <= R.POST_CAP else np.sort(rng.choice(idx, R.POST_CAP, replace=False))
    reps = np.stack([D.dm_reconstruct(draws[j], C[ridx], depth, rng) for j in rng.choice(len(draws), R.POST_DRAWS, replace=False)])
    reps = reps / reps.sum(-1, keepdims=True)
    res = dict(study=a.study, seed=a.seed, model='DM (single population, Bayesian)', n_train=int((~test).sum()),
               n_test=int(test.sum()), K=int(X.shape[1]), seconds_mle=t_mle, seconds_bayes=t_b,
               rhat_log_alpha_max=float(r.max()), rhat_share_over_1_1=float((r > 1.1).mean()),
               alpha0_median=float(np.median(draws.sum(1))), share_alpha_below_1=float((np.median(draws, 0) < 1).mean()),
               gen=R.score_generation(real, g / g.sum(1, keepdims=True)),
               gen_mle=R.score_generation(real, gm / gm.sum(1, keepdims=True)),
               recon=R.score_recon(P[ridx], reps), vae=R.vae_scores(a.study, a.seed),
               training_rows_reference=R.training_reference(real, P[~test]))
    out = ROOT / 'outputs/dm_bayes_single' / f's{a.seed}' / a.study; out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'draws.npz', chains=chains.astype(np.float32), mle=mle)
    (out / 'scores.json').write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps({k: res[k] for k in ('study', 'rhat_log_alpha_max', 'alpha0_median', 'gen', 'gen_mle', 'recon')}, indent=1))


if __name__ == '__main__':
    main()
