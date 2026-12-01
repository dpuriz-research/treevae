#!/usr/bin/env python
"""How sensitive are the single-population Gibbs samplers to the root count depth?

One study's relative abundances are redrawn as counts at a ladder of fixed depths.
The draws are nested: 1e6 reads per row from the proportions, then each lower rung
is a multivariate-hypergeometric subsample of the rung above, so every rung is
marginally Multinomial(depth, p) and the rungs differ only by depth.

Arms, each fitted on the training rows and scored on the held-out rows AT THE
SAME DEPTH with run_ltn_gibbs_single's scorer:
  ltn_glasso  PG Gibbs LTN, graphical lasso lambda=10 (gibbs_ltn's default)
  ltn_diag    PG Gibbs LTN, diagonal Omega (independent splits, DTM's budget)
  dtm         single-population Bayesian DTM (random-walk Metropolis per node)

For the LTN arms chain 0 uses the authors' start (psi = +-5 at 0-of-n splits,
Wishart Omega) and chain 1 the depth-aware 'logn' start (psi = -+log(n+1)), so
R-hat between them measures sensitivity to the start as well as mixing.

    python experiments/ltn_gibbs_depth.py fit   --study ZeeviD_2015 --depth 100000 --cov glasso --chain 0
    python experiments/ltn_gibbs_depth.py dtm   --study ZeeviD_2015 --depth 100000
    python experiments/ltn_gibbs_depth.py score --study ZeeviD_2015 --depth 100000
    python experiments/ltn_gibbs_depth.py summary
"""
import argparse, json, logging, sys, time
from collections import OrderedDict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'experiments')]
from treevae import ltn_gibbs as G  # noqa: E402

OUT = ROOT / 'outputs/ltn_gibbs_depth'
DEPTHS = (1000, 10000, 100000, 1000000)
SEED = 7000


def load(study, seed=0):
    """Held-out split, tree masks and the training/test proportions of one study."""
    import evaluate_cov_frobenius as ecf
    args = argparse.Namespace(tail_temp=1.0, tail_cutoff=1e-3, min_batch_n=15, require_holdout=True)
    run = ROOT / f'outputs/hsingle/s{seed}/{study}/hs_{study}_ltn_mlpdec'
    _, bundle, _, _, _, test = ecf.load_run(run, OrderedDict(), args, logging.getLogger('x'))
    P = bundle['dataset'].props.numpy().astype(np.float64)
    P = P / P.sum(1, keepdims=True)
    return P, np.asarray(test, bool), bundle['left_mask'].numpy(), bundle['parent_mask'].numpy()


def counts_at(P, study, depth):
    """Nested multinomial counts: 1e6 from P, then hypergeometric thinning down the ladder."""
    rng = np.random.default_rng([SEED, sum(map(ord, study))])
    C = np.stack([rng.multinomial(max(DEPTHS), p) for p in P]).astype(np.int64)
    for d in sorted(DEPTHS, reverse=True)[1:]:
        if d < depth:
            break
        C = np.stack([rng.multivariate_hypergeometric(c, d) for c in C])
    assert (C.sum(1) == depth).all()
    return C.astype(np.float64)


def data_diagnostics(C, left, parent):
    """What the sampler sees: absent subtrees (no data on psi) and one-sided splits (censored psi)."""
    Y, YL = G.node_counts(C, left, parent)
    obs = Y > 0
    one_sided = obs & ((YL == 0) | (YL == Y))
    return dict(richness=float((C > 0).sum(1).mean()), zero_fraction=float((C == 0).mean()),
                node_absent=float((~obs).mean()), node_one_sided=float(one_sided.mean()),
                node_one_sided_of_observed=float(one_sided.sum() / max(obs.sum(), 1)))


def outdir(study, depth):
    d = OUT / study / f'd{depth}'; d.mkdir(parents=True, exist_ok=True); return d


def fit(a):
    P, test, left, parent = load(a.study)
    C = counts_at(P, a.study, a.depth)
    Y, YL = G.node_counts(C[~test], left, parent)
    init = 'reference' if a.chain == 0 else 'logn'
    t = time.time()
    d = G.LTNGibbs(lam=10.0, seed=100 + a.chain, init=init, cov=a.cov).run(Y, YL, a.iters, a.burn, a.thin, log_every=1000)
    np.savez_compressed(outdir(a.study, a.depth) / f'ltn_{a.cov}_chain{a.chain}.npz',
                        mu=d['mu'].astype(np.float32), Omega=d['Omega'].astype(np.float32),
                        seconds=time.time() - t, iters=a.iters, burn=a.burn, thin=a.thin, init=init,
                        sampler_version=G.SAMPLER_VERSION)
    print(f'{a.study} depth {a.depth} {a.cov} chain {a.chain} ({init}): {len(Y)} rows, {time.time()-t:.0f}s', flush=True)


def dtm(a):
    from treevae import dtm_bayes as D
    P, test, left, parent = load(a.study)
    C = counts_at(P, a.study, a.depth)
    Y, YL = G.node_counts(C[~test], left, parent)
    t = time.time()
    chains = np.stack([D.fit_bayes(Y, YL, 6000, 2000, 4, seed=c) for c in range(2)])
    np.savez_compressed(outdir(a.study, a.depth) / 'dtm.npz', chains=chains.astype(np.float32), seconds=time.time() - t)
    print(f'{a.study} depth {a.depth} DTM: {time.time()-t:.0f}s', flush=True)


def ess(x):
    """Bulk ESS (Geyer initial-positive-sequence, chains pooled) per column of x: (chains, draws, k)."""
    x = np.asarray(x, np.float64); m, n = x.shape[:2]
    xc = x - x.mean(1, keepdims=True)
    f = np.fft.rfft(xc, n=2 * n, axis=1)
    ac = np.fft.irfft(f * np.conj(f), axis=1)[:, :n]
    var_w = ac[:, :1] / n
    ac = ac / np.maximum(ac[:, :1], 1e-300)
    W = (var_w[:, 0]).mean(0) * n / (n - 1)
    B = n * x.mean(1).var(0, ddof=1) if m > 1 else 0.0
    vplus = (n - 1) / n * W + B / n
    rho = 1 - (W - (var_w * ac).mean(0) * n / (n - 1)) / np.maximum(vplus, 1e-300)
    out = np.empty(rho.shape[1])
    for k in range(rho.shape[1]):
        s = 0.0
        for t in range(1, n - 1, 2):
            pair = rho[t, k] + rho[t + 1, k]
            if pair < 0:
                break
            s += pair
        out[k] = m * n / (1 + 2 * s)
    return out


def score(a):
    import run_ltn_gibbs_single as R
    P, test, left, parent = load(a.study)
    C = counts_at(P, a.study, a.depth)
    out = outdir(a.study, a.depth)
    Pd = C / C.sum(1, keepdims=True); idx = np.flatnonzero(test); real = Pd[idx]
    res = dict(study=a.study, depth=a.depth, n_train=int((~test).sum()), n_test=int(test.sum()),
               data_train=data_diagnostics(C[~test], left, parent),
               training_rows_reference=R.training_reference(real, Pd[~test]), arms={})
    n_gen = max(len(idx), R.GEN)
    for cov in ('glasso', 'diag'):
        files = sorted(out.glob(f'ltn_{cov}_chain*.npz'))
        if not files:
            continue
        ch = [np.load(f) for f in files]
        k = min(len(c['mu']) for c in ch)
        mu = np.stack([c['mu'][:k] for c in ch]).astype(np.float64)
        Om = np.stack([c['Omega'][:k] for c in ch]).astype(np.float64)
        sd = np.sqrt(np.stack([np.diagonal(np.linalg.inv(o), axis1=1, axis2=2) for o in Om]))
        arm = dict(chains=len(ch), inits=[str(c['init']) for c in ch], draws_per_chain=k,
                   seconds_per_chain=[float(c['seconds']) for c in ch],
                   posterior_mean_sd_psi_median=float(np.median(sd.mean((0, 1)))),
                   posterior_mean_sd_psi_max=float(sd.mean((0, 1)).max()))
        if len(ch) > 1:
            r_mu, r_sd = R.rhat(mu), R.rhat(sd)
            arm.update(rhat_mu_max=float(r_mu.max()), rhat_mu_share_over_1_1=float((r_mu > 1.1).mean()),
                       rhat_sd_max=float(r_sd.max()), rhat_sd_share_over_1_1=float((r_sd > 1.1).mean()),
                       ess_mu_min=float(ess(mu).min()), ess_mu_median=float(np.median(ess(mu))),
                       ess_sd_min=float(ess(sd).min()), ess_sd_median=float(np.median(ess(sd))))
        rng = np.random.default_rng(SEED)
        draws = dict(mu=mu.reshape(-1, mu.shape[-1]), Omega=Om.reshape(-1, *Om.shape[2:]))
        g = G.generate(draws, n_gen, a.depth, left, parent, rng)
        arm['gen'] = R.score_generation(real, g / g.sum(1, keepdims=True))
        arm['gen_per_chain'] = []
        for j in range(len(ch)):
            rng = np.random.default_rng(SEED + 1 + j)
            g = G.generate(dict(mu=mu[j], Omega=Om[j]), n_gen, a.depth, left, parent, rng)
            s = R.score_generation(real, g / g.sum(1, keepdims=True))
            arm['gen_per_chain'].append({x: s[x] for x in ('bc_energy', 'clr_rel_off', 'extra_taxa')})
        res['arms'][f'ltn_{cov}'] = arm
    if (out / 'dtm.npz').exists():
        from treevae import dtm_bayes as D
        f = np.load(out / 'dtm.npz'); chains = f['chains'].astype(np.float64)
        rng = np.random.default_rng(SEED)
        g = D.generate(chains.reshape(-1, *chains.shape[2:]), n_gen, a.depth, left, parent, rng)
        res['arms']['dtm'] = dict(seconds=float(f['seconds']),
                                  rhat_max=float(max(R.rhat(chains[..., 0]).max(), R.rhat(chains[..., 1]).max())),
                                  ess_min=float(min(ess(chains[..., 0]).min(), ess(chains[..., 1]).min())),
                                  gen=R.score_generation(real, g / g.sum(1, keepdims=True)))
    (out / 'scores.json').write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps(res, indent=1), flush=True)


def summary(a):
    rows = []
    for f in sorted(OUT.glob('*/d*/scores.json')):
        r = json.loads(f.read_text())
        for arm, v in r['arms'].items():
            rows.append(dict(study=r['study'], depth=r['depth'], arm=arm,
                             richness=r['data_train']['richness'], one_sided=r['data_train']['node_one_sided_of_observed'],
                             absent=r['data_train']['node_absent'],
                             rhat=v.get('rhat_mu_max', v.get('rhat_max')), rhat_sd=v.get('rhat_sd_max'),
                             ess=v.get('ess_mu_min', v.get('ess_min')), ess_sd=v.get('ess_sd_min'),
                             cov=v['gen']['clr_rel_off'], bc=v['gen']['bc_energy'], extra=v['gen']['extra_taxa'],
                             cov_chains=[c['clr_rel_off'] for c in v.get('gen_per_chain', [])],
                             sec=np.mean(v['seconds_per_chain']) if 'seconds_per_chain' in v else v.get('seconds')))
    rows.sort(key=lambda r: (r['study'], r['arm'], r['depth']))
    fmt = lambda x, p=3: '-' if x is None else f'{x:.{p}f}'
    print(f"{'study':16s} {'arm':11s} {'depth':>8s} {'rich':>5s} {'1side':>5s} {'absent':>6s} {'Rhat_mu':>7s} {'Rhat_sd':>7s} {'ESSmu':>6s} {'ESSsd':>6s} {'covErr':>6s} {'perchain':>13s} {'BC':>6s} {'extra':>6s} {'sec':>6s}")
    for r in rows:
        print(f"{r['study']:16s} {r['arm']:11s} {r['depth']:8d} {r['richness']:5.1f} {r['one_sided']:5.2f} {r['absent']:6.2f} "
              f"{fmt(r['rhat'],2):>7s} {fmt(r['rhat_sd'],2):>7s} {fmt(r['ess'],0):>6s} {fmt(r['ess_sd'],0):>6s} {r['cov']:6.3f} "
              f"{'/'.join(f'{c:.2f}' for c in r['cov_chains']):>13s} {r['bc']:6.3f} {r['extra']:6.1f} {fmt(r['sec'],0):>6s}")
    (OUT / 'summary.json').write_text(json.dumps(rows, indent=1, default=float) + '\n')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['fit', 'dtm', 'score', 'summary', 'diag'])
    ap.add_argument('--study'); ap.add_argument('--depth', type=int)
    ap.add_argument('--cov', default='glasso', choices=['glasso', 'diag']); ap.add_argument('--chain', type=int, default=0)
    ap.add_argument('--iters', type=int, default=6000); ap.add_argument('--burn', type=int, default=2000)
    ap.add_argument('--thin', type=int, default=5)
    a = ap.parse_args()
    if a.mode == 'diag':
        P, test, left, parent = load(a.study)
        for d in DEPTHS:
            print(d, data_diagnostics(counts_at(P, a.study, d)[~test], left, parent), flush=True)
        return
    {'fit': fit, 'dtm': dtm, 'score': score, 'summary': summary}[a.mode](a)


if __name__ == '__main__':
    main()
