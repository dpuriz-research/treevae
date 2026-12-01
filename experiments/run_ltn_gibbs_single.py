#!/usr/bin/env python
"""The paper's LTN (Polya-Gamma block Gibbs, src/treevae/ltn_gibbs.py) on ONE
healthy-cohort study at a time, scored exactly like that study's VAE fits.

Data, split and scoring are the per-study ('each fit alone') runs':
outputs/hsingle/s<seed>/<study>/  -- the study alone, the cohort's 137 taxa,
100,000 reads, its 70/30 held-out split. The sampler sees the training rows only.

  fit    one chain: draws of (mu, Omega) after burn-in, thinned
  score  both chains: R-hat for mu and Sigma's diagonal, then on the held-out rows
         generation (500 posterior-predictive draws): Bray-Curtis energy,
             richness, debiased CLR covariance error  (cov_debiased, prior mode)
         reconstruction (10 posterior draws per held-out row): paired Bray-Curtis
             and plug-in CLR covariance error  (cov_debiased, posterior mode)
         and the same numbers for the study's VAE fits (DM, DTM, LTN; neural / none)

    python experiments/run_ltn_gibbs_single.py fit   --study MehtaRS_2018 --chain 0 [--init logn --iters 30000 ...]
    python experiments/run_ltn_gibbs_single.py score --study MehtaRS_2018 [--out-root outputs/ltn_gibbs_single_long]
"""
import argparse, json, logging, sys, time
from collections import OrderedDict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'experiments')]
from treevae import ltn_gibbs as G  # noqa: E402

SEED, GEN, POST_CAP, POST_DRAWS = 7000, 500, 300, 10
VAE_CELLS = ('dm_mlpdec', 'dm_nodec', 'dtm_mlpdec', 'dtm_nodec', 'ltn_mlpdec', 'ltn_nodec')


def load(study, seed):
    import evaluate_cov_frobenius as ecf
    args = argparse.Namespace(tail_temp=1.0, tail_cutoff=1e-3, min_batch_n=15, require_holdout=True)
    run = ROOT / f'outputs/hsingle/s{seed}/{study}/hs_{study}_ltn_mlpdec'
    _, bundle, batches, _, cfg, test = ecf.load_run(run, OrderedDict(), args, logging.getLogger('x'))
    C = bundle['dataset'].counts.numpy().astype(np.float64)
    return C, test, bundle['left_mask'].numpy(), bundle['parent_mask'].numpy(), cfg


def rhat(x):
    c = np.asarray(x, np.float64); n = c.shape[1]
    if len(c)<2 or n<2:
        return np.full(c.shape[2:], np.nan)
    W = c.var(1, ddof=1).mean(0); B = n * c.mean(1).var(0, ddof=1)
    return np.sqrt(((n - 1) / n * W + B / n) / W)


def score_generation(real, gen):
    import cov_debiased as cd
    from evaluate_cov_frobenius import cov_terms
    from evaluate_paper_metrics import bray_curtis, energy_distance
    tc = cd.debiased_terms(cd.to_space(real, 'clr'), cd.to_space(gen, 'clr'))
    tp = cd.debiased_terms(cd.to_space(real, 'prop'), cd.to_space(gen, 'prop'))
    f = cov_terms(real, gen, True)
    return dict(bc_energy=energy_distance(real, gen, bray_curtis, 500, np.random.default_rng(SEED)),
                F=f['offdiag_rel'], F_reference=f['offdiag_floor_rel'],
                F_raw=f['offdiag'], F_denominator=f['real_offdiag_norm'],
                zero_fraction_real=float((real==0).mean()),zero_fraction_generated=float((gen==0).mean()),
                prevalence_rmse=float(np.sqrt(np.mean(((real>0).mean(0)-(gen>0).mean(0))**2))),
                richness_rmse=float(abs((real > 0).sum(1).mean() - (gen > 0).sum(1).mean())),
                clr_rel_off=tc['d2_off'] / tc['n2_off'], clr_rel_diag=tc['d2_diag'] / tc['n2_diag'],
                prop_rel_off=tp['d2_off'] / tp['n2_off'],
                extra_taxa=float((gen > 0).sum(1).mean() - (real > 0).sum(1).mean()))


def score_recon(rr, rep):
    import cov_debiased as cd
    pc = cd.plugin_terms(cd.to_space(rr, 'clr'), cd.to_space(rep.reshape(-1, rr.shape[1]), 'clr'))
    return dict(bc_paired=float((0.5 * np.abs(rep - rr[None]).sum(-1)).mean()), clr_rel_off=pc['d2_off'] / pc['n2_off'],
                extra_taxa=float((rep > 0).sum(-1).mean() - (rr > 0).sum(1).mean()))


def vae_scores(study, seed):
    vae = {}
    for cell in VAE_CELLS:
        r = ROOT / f'outputs/hsingle/s{seed}/{study}/hs_{study}_{cell}'
        try:
            pr, po = json.loads((r / 'metrics_covd_prior.json').read_text()), json.loads((r / 'metrics_covd_posterior.json').read_text())
        except FileNotFoundError:
            continue
        vae[cell] = dict(gen_bc_energy=pr['bc_energy'], gen_richness_rmse=pr['richness_rmse'], gen_clr_rel_off=pr['clr_rel_off'],
                         gen_clr_rel_diag=pr['clr_rel_diag'], recon_bc_paired=po['bc_paired'], recon_clr_rel_off=po['clr_rel_off'])
    return vae


def training_reference(real, train):
    import cov_debiased as cd
    from evaluate_paper_metrics import bray_curtis, energy_distance
    tt = cd.debiased_terms(cd.to_space(real, 'clr'), cd.to_space(train, 'clr'))
    return dict(bc_energy=energy_distance(real, train, bray_curtis, 500, np.random.default_rng(SEED)),
                clr_rel_off=tt['d2_off'] / tt['n2_off'],
                extra_taxa=float((train > 0).sum(1).mean() - (real > 0).sum(1).mean()))


def fit(a):
    C, test, left, parent, cfg = load(a.study, a.seed)
    Y, YL = G.node_counts(C[~test], left, parent)
    t = time.time()
    lam = None if a.lam == 'hp' else float(a.lam)
    sampler = G.LTNGibbs(lam=lam, seed=1000 * a.seed + a.chain, init=a.init, cov=a.cov, pg=a.pg)
    d = sampler.run(Y, YL, a.iters, a.burn, a.thin, log_every=1000)
    out = ROOT / a.out_root / f's{a.seed}' / a.study; out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f'chain{a.chain}.npz', mu=d['mu'].astype(np.float32), Omega=d['Omega'].astype(np.float32),
                        lam=d['lam'], seconds=time.time() - t, n_train=len(Y), p=Y.shape[1],
                        iters=a.iters, burn=a.burn, thin=a.thin, init=a.init, cov=a.cov, lam_setting=str(a.lam),
                        sampler_version=G.SAMPLER_VERSION, mu_prior_var=G.MU_PRIOR_VAR,
                        pg_backend=a.pg, pg_large_draws=getattr(sampler,'pg_large_draws',0),
                        pg_observed_draws=getattr(sampler,'pg_observed_draws',0),
                        pg_max_abs_tilt=getattr(sampler,'pg_max_abs_tilt',0.))
    print(f'{a.study} chain {a.chain}: {len(Y)} rows x {Y.shape[1]} nodes, {a.iters} iterations in {time.time()-t:.0f}s')


def score(a):
    C, test, left, parent, cfg = load(a.study, a.seed)
    out = ROOT / a.out_root / f's{a.seed}' / a.study
    chains = [np.load(p) for p in sorted(out.glob('chain*.npz'))]
    if not chains:
        raise RuntimeError('No LTN chains found at '+str(out))
    for chain in chains:
        if 'lam_setting' in chain and str(chain['lam_setting']) == 'hp':
            if 'sampler_version' not in chain or str(chain['sampler_version']) != G.SAMPLER_VERSION:
                raise RuntimeError('Adaptive-lambda chain predates the collapsed-update correction; refit before scoring: '+str(out))
    mu = np.stack([c['mu'] for c in chains]).astype(np.float64)
    Om = np.stack([c['Omega'] for c in chains]).astype(np.float64)
    Sig_diag = np.stack([np.diagonal(np.linalg.inv(o), axis1=1, axis2=2) for o in Om])
    r_mu, r_sig = rhat(mu), rhat(Sig_diag)
    draws = dict(mu=mu.reshape(-1, mu.shape[-1]), Omega=Om.reshape(-1, *Om.shape[2:]))
    rng = np.random.default_rng(SEED)
    P = C / C.sum(1, keepdims=True)
    idx = np.flatnonzero(test); real = P[idx]; depth = float(C[0].sum())
    g = G.generate(draws, max(len(idx), GEN), depth, left, parent, rng)
    res = dict(study=a.study, seed=a.seed, model='LTN (Polya-Gamma Gibbs)', cov=str(chains[0]['cov']) if 'cov' in chains[0] else 'glasso',
               lam_setting=str(chains[0]['lam_setting']) if 'lam_setting' in chains[0] else '10', lam_mean=float(np.mean([c['lam'].mean() for c in chains])), init=str(chains[0]['init']) if 'init' in chains[0] else 'reference',
               n_train=int((~test).sum()), n_test=int(test.sum()), p=int(mu.shape[-1]),
               chains=len(chains), draws_per_chain=int(mu.shape[1]), seconds_per_chain=[float(c['seconds']) for c in chains],
               sampler_version=str(chains[0]['sampler_version']) if 'sampler_version' in chains[0] else 'v1_fixed_lambda_valid',
               convergence_assessed=len(chains)>1,
               rhat_mu_max=float(r_mu.max()) if len(chains)>1 else None,
               rhat_mu_share_over_1_1=float((r_mu > 1.1).mean()) if len(chains)>1 else None,
               rhat_sigma_diag_max=float(r_sig.max()) if len(chains)>1 else None,
               rhat_sigma_diag_share_over_1_1=float((r_sig > 1.1).mean()) if len(chains)>1 else None,
               gen=score_generation(real, g / g.sum(1, keepdims=True)))
    # reconstruction: psi of each held-out row given its counts, under posterior draws of (mu, Omega)
    ridx = idx if len(idx) <= POST_CAP else np.sort(rng.choice(idx, POST_CAP, replace=False))
    Yt, YLt = G.node_counts(C[ridx], left, parent); kap = YLt - Yt / 2
    start = G.init_psi_logn if res['init'] == 'logn' else G.init_psi
    reps = []
    for j in rng.choice(len(draws['mu']), POST_DRAWS, replace=False):
        psi = start(Yt, YLt)
        for _ in range(a.recon_steps):
            psi = G.draw_psi(kap, G.draw_pg(Yt, psi, rng), draws['Omega'][j], draws['mu'][j], rng)
        cnt = np.stack([rng.multinomial(int(depth), q) for q in G.psi_to_props(psi, left, parent)])
        reps.append(cnt / cnt.sum(1, keepdims=True))
    res['recon'] = score_recon(P[ridx], np.stack(reps)); res['recon_steps'] = a.recon_steps
    res['vae'] = vae_scores(a.study, a.seed)
    res['training_rows_reference'] = training_reference(real, P[~test])
    (out / 'scores.json').write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps({k: res[k] for k in ('study', 'rhat_mu_max', 'rhat_sigma_diag_max', 'gen', 'recon')}, indent=1))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['fit', 'score'])
    ap.add_argument('--study', required=True); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--chain', type=int, default=0)
    ap.add_argument('--lam', default='10', help="fixed graphical-lasso lambda, or 'hp' for the Gamma(1, 0.01) hyperprior")
    ap.add_argument('--cov', default='glasso', choices=['glasso', 'diag'])
    ap.add_argument('--iters', type=int, default=5000); ap.add_argument('--burn', type=int, default=2000)
    ap.add_argument('--thin', type=int, default=5); ap.add_argument('--init', default='reference', choices=['reference', 'logn'])
    ap.add_argument('--pg',default='robust',choices=['polyagamma','robust'])
    ap.add_argument('--out-root', default='outputs/ltn_gibbs_single'); ap.add_argument('--recon-steps', type=int, default=30)
    a = ap.parse_args()
    fit(a) if a.mode == 'fit' else score(a)


if __name__ == '__main__':
    main()
