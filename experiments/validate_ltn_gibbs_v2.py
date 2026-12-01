#!/usr/bin/env python
"""Two further validations of the PG Gibbs LTN sampler (src/treevae/ltn_gibbs.py).

geweke   Geweke (2004) "getting it right" for the WHOLE sampler, done so that neither
         burn-in bias nor autocorrelation can masquerade as (or hide) an error:
         K independent successive-conditional chains, each STARTED FROM A PRIOR DRAW
         (a state of a long no-data block-Gibbs prior chain, spaced far apart), and
         K independent prior chains; standard errors from the spread of the per-chain
         means (honest under any autocorrelation). Same 4-leaf tree, N=5, depth 30 and
         statistics as validate_ltn_gibbs.py check 3. One array task = one chain pair.
recovery Parameter and generation recovery at the REAL problem's scale: truth (mu, Sigma)
         = the posterior mean of the ZeeviD_2015 fit (136 nodes, real tree), N=630 rows
         simulated at 100,000 reads, fitted from the authors' start (chain 0) and the
         logn start (chain 1), 6,000 iterations. One array task = one chain; 'score'
         collects R-hat, ESS, interval coverage and generation error against the truth.

    python experiments/validate_ltn_gibbs_v2.py geweke --chain 0
    python experiments/validate_ltn_gibbs_v2.py geweke-collect
    python experiments/validate_ltn_gibbs_v2.py recovery --chain 0
    python experiments/validate_ltn_gibbs_v2.py recovery-score
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'experiments')]
from treevae import ltn_gibbs as G  # noqa: E402
from validate_ltn_gibbs import tree4, simulate_counts, stats, stat_names  # noqa: E402

OUT = ROOT / 'outputs/ltn_gibbs_validation_v2'
LAM, N_G, DEPTH_G, P_G = 10.0, 5, 30, 3


def tag(a):
    return '' if a.pg == 'polyagamma' else '_' + a.pg


def prior_state(rng, sweeps):
    """(Omega, tau) after `sweeps` no-data block-Gibbs sweeps from the identity."""
    Om = np.eye(P_G); tau = G.draw_tau(Om, LAM, rng)
    for _ in range(sweeps):
        Om = G.draw_omega(np.zeros((P_G, P_G)), 0, Om, tau, LAM, rng); tau = G.draw_tau(Om, LAM, rng)
    return Om, tau


def geweke(a):
    rng = np.random.default_rng([2024, a.chain]); left, parent = tree4()
    # prior side: an independent prior chain, long burn-in, thinned
    Om, tau = prior_state(rng, 5000); marg = []
    for _ in range(a.T):
        for _ in range(10):
            Om = G.draw_omega(np.zeros((P_G, P_G)), 0, Om, tau, LAM, rng); tau = G.draw_tau(Om, LAM, rng)
        mu = rng.normal(0, np.sqrt(G.MU_PRIOR_VAR), P_G)
        marg.append(stats(mu, Om, rng.multivariate_normal(mu, np.linalg.inv(Om), size=N_G)))
    # successive-conditional side: started from an (approximately exact) prior draw
    Om0, tau0 = prior_state(rng, 5000)
    mu0 = rng.normal(0, np.sqrt(G.MU_PRIOR_VAR), P_G)
    psi0 = rng.multivariate_normal(mu0, np.linalg.inv(Om0), size=N_G)
    s = G.LTNGibbs(lam=LAM, seed=int(rng.integers(1 << 31)), pg=a.pg)
    Y, YL = G.node_counts(simulate_counts(psi0, DEPTH_G, left, parent, rng), left, parent)
    s.init(Y, YL); s.Omega, s.mu, s.psi, s.tau = Om0, mu0, psi0, tau0
    succ = []
    for _ in range(a.T):
        y = simulate_counts(s.psi, DEPTH_G, left, parent, rng)
        s.Y, s.YL = G.node_counts(y, left, parent); s.kappa = s.YL - s.Y / 2
        s.step()
        succ.append(stats(s.mu, s.Omega, s.psi))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f'geweke{tag(a)}_chain{a.chain}.npz', marg=np.mean(marg, 0), succ=np.mean(succ, 0), T=a.T)
    print('chain', a.chain, 'done', flush=True)


def geweke_collect(a):
    f = sorted(OUT.glob(f'geweke{tag(a)}_chain*.npz')); m = np.stack([np.load(x)['marg'] for x in f]); s = np.stack([np.load(x)['succ'] for x in f])
    K = len(f); se = np.sqrt(m.var(0, ddof=1) / K + s.var(0, ddof=1) / K); z = (s.mean(0) - m.mean(0)) / se
    rows = [dict(stat=n, prior_side=float(pm), gibbs_side=float(gm), z=float(zz))
            for n, pm, gm, zz in zip(stat_names(P_G), m.mean(0), s.mean(0), z)]
    from scipy import stats as st
    res = dict(chains=K, sweeps_per_chain=int(np.load(f[0])['T']), max_abs_z=float(np.abs(z).max()),
               share_abs_z_over_2=float((np.abs(z) > 2).mean()),
               bonferroni_p_min=float(min(1, len(z) * 2 * st.t.sf(np.abs(z).max(), K - 1))), stats=rows)
    (OUT / f'geweke{tag(a)}.json').write_text(json.dumps(res, indent=1) + '\n')
    for r in rows:
        print(f"{r['stat']:22s} prior {r['prior_side']:9.4f} gibbs {r['gibbs_side']:9.4f} z {r['z']:6.2f}")
    print({k: v for k, v in res.items() if k != 'stats'})


def truth():
    import run_ltn_gibbs_single as R
    C, test, left, parent, _ = R.load('ZeeviD_2015', 0)
    ch = np.load(ROOT / 'outputs/ltn_gibbs_lam/10/s0/ZeeviD_2015/chain0.npz')
    mu = ch['mu'].astype(float).mean(0); Sig = np.linalg.inv(ch['Omega'].astype(float)).mean(0)
    Sig = (Sig + Sig.T) / 2
    return mu, Sig, left, parent, C[~test]


def recovery(a):
    mu, Sig, left, parent, real = truth()
    rng = np.random.default_rng(123)                       # same simulated data for both chains
    psi = rng.multivariate_normal(mu, Sig, size=630)
    X = simulate_counts(psi, 100000, left, parent, rng); Y, YL = G.node_counts(X, left, parent)
    t = time.time()
    d = G.LTNGibbs(lam=LAM, seed=300 + a.chain, init='reference' if a.chain == 0 else 'logn').run(Y, YL, 6000, 2000, 5, log_every=1000)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f'recovery_chain{a.chain}.npz', mu=d['mu'].astype(np.float32), Omega=d['Omega'].astype(np.float32),
                        seconds=time.time() - t)
    print('recovery chain', a.chain, f'{time.time()-t:.0f}s', flush=True)


def recovery_score(a):
    import run_ltn_gibbs_single as R
    from ltn_gibbs_depth import ess, data_diagnostics
    mu_t, Sig_t, left, parent, real = truth()
    rng = np.random.default_rng(123)
    psi = rng.multivariate_normal(mu_t, Sig_t, size=630)
    X = simulate_counts(psi, 100000, left, parent, rng); Y, YL = G.node_counts(X, left, parent)
    ch = [np.load(OUT / f'recovery_chain{c}.npz') for c in range(2)]
    mu = np.stack([c['mu'] for c in ch]).astype(float); Om = np.stack([c['Omega'] for c in ch]).astype(float)
    Sig = np.stack([np.linalg.inv(o) for o in Om]); sd = np.sqrt(np.diagonal(Sig, axis1=2, axis2=3))
    informative = (Y > 0).mean(0) >= 0.5                     # nodes observed in at least half the rows
    def cover(draws, true):
        lo, hi = np.quantile(draws.reshape(-1, *draws.shape[2:]), [.025, .975], axis=0)
        return (lo <= true) & (true <= hi)
    cm, cs = cover(mu, mu_t), cover(sd, np.sqrt(np.diag(Sig_t)))
    iu = np.triu_indices(len(mu_t), 1); cr = cover(Sig[..., iu[0], iu[1]], Sig_t[iu])
    pm = Sig.reshape(-1, *Sig.shape[2:]).mean(0)
    res = dict(data_simulated=data_diagnostics(X, left, parent), data_real=data_diagnostics(real, left, parent),
               rhat_mu_max=float(R.rhat(mu).max()), rhat_sd_max=float(R.rhat(sd).max()),
               rhat_mu_share_over_1_1=float((R.rhat(mu) > 1.1).mean()),
               ess_mu_min=float(ess(mu).min()), ess_mu_median=float(np.median(ess(mu))),
               ess_sd_min=float(ess(sd).min()), ess_sd_median=float(np.median(ess(sd))),
               coverage95_mu_all=float(cm.mean()), coverage95_mu_informative=float(cm[informative].mean()),
               coverage95_sd_all=float(cs.mean()), coverage95_sd_informative=float(cs[informative].mean()),
               coverage95_cov_offdiag=float(cr.mean()),
               sigma_rel_frob_err_informative=float(np.linalg.norm((pm - Sig_t)[np.ix_(informative, informative)]) /
                                                    np.linalg.norm(Sig_t[np.ix_(informative, informative)])),
               n_informative_nodes=int(informative.sum()), seconds=[float(c['seconds']) for c in ch])
    # generation: posterior predictive vs a large sample from the true LTN, same scorer as the study fits
    true_sample = simulate_counts(rng.multivariate_normal(mu_t, Sig_t, size=2000), 100000, left, parent, rng)
    draws = dict(mu=mu.reshape(-1, mu.shape[-1]), Omega=Om.reshape(-1, *Om.shape[2:]))
    g = G.generate(draws, 2000, 100000, left, parent, rng)
    P_true = true_sample / true_sample.sum(1, keepdims=True)
    res['gen_vs_truth'] = R.score_generation(P_true, g / g.sum(1, keepdims=True))
    res['truth_vs_truth'] = R.score_generation(P_true, X / X.sum(1, keepdims=True))   # the fitted rows themselves
    (OUT / 'recovery.json').write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['geweke', 'geweke-collect', 'recovery', 'recovery-score'])
    ap.add_argument('--chain', type=int, default=0); ap.add_argument('--T', type=int, default=30000)
    ap.add_argument('--pg', default='polyagamma', choices=['polyagamma', 'robust']); a = ap.parse_args()
    {'geweke': geweke, 'geweke-collect': geweke_collect, 'recovery': recovery, 'recovery-score': recovery_score}[a.mode](a)
