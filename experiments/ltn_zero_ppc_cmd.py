#!/usr/bin/env python
"""The LTN paper's zero posterior-predictive check (v5 Sec. 4.3, Fig. 10) on cMD single studies.

For each study and model, R replicate datasets the size of the real one are drawn
from the posterior predictive (Gibbs LTN, Bayesian DTM: a fresh posterior draw per
replicate) or from the fitted generator (VAE: point estimate). Against the real rows:
  per-OTU   zero fraction of each taxon: share of taxa whose observed value lies in the
            replicate 95% interval (the paper's Fig. 10a), RMSE of the predictive mean
  per-sample zero fraction of each sample: KS distance between the observed and the
            pooled generated distributions (Fig. 10b shows intervals per sample; with
            exchangeable samples the distribution is the comparable object), and
            share of observed per-sample zero fractions inside the generated 2.5-97.5%
            range
The paper checks in-sample (training rows); the held-out rows are scored too.

    python experiments/ltn_zero_ppc_cmd.py --studies ZeeviD_2015 LifeLinesDeep_2016 MehtaRS_2018
"""
import argparse, json, logging, sys
from collections import OrderedDict
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'experiments')]
from treevae import ltn_gibbs as G  # noqa: E402
from treevae import dtm_bayes as D  # noqa: E402

DEPTH, R = 100000, 200


def ks(a, b):
    grid = np.sort(np.concatenate([a, b]))
    return float(np.abs(np.searchsorted(np.sort(a), grid, 'right') / len(a)
                        - np.searchsorted(np.sort(b), grid, 'right') / len(b)).max())


def check(real, reps):
    """real (n, K) counts; reps (R, n, K) counts."""
    zo, zr = (real == 0).mean(0), (reps == 0).mean(1)                 # per OTU: (K,), (R, K)
    lo, hi = np.quantile(zr, [.025, .975], axis=0)
    so, sr = (real == 0).mean(1), (reps == 0).mean(2).ravel()         # per sample
    slo, shi = np.quantile(sr, [.025, .975])
    return dict(otu_coverage95=float(((lo <= zo) & (zo <= hi)).mean()),
                otu_rmse=float(np.sqrt(np.mean((zr.mean(0) - zo) ** 2))),
                otu_mean_abs_bias=float(np.mean(np.abs(zr.mean(0) - zo))),
                sample_ks=ks(so, sr), sample_in_range=float(((slo <= so) & (so <= shi)).mean()),
                zero_frac_real=float(zo.mean()), zero_frac_gen=float(zr.mean()))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--studies', nargs='+', required=True)
    ap.add_argument('--gibbs-root', default='outputs/ltn_gibbs_lam/10')
    ap.add_argument('--out', default='outputs/ltn_zero_ppc_cmd'); a = ap.parse_args()
    import evaluate_cov_frobenius as ecf
    torch.set_num_threads(2)
    args = argparse.Namespace(tail_temp=1.0, tail_cutoff=1e-3, min_batch_n=15, require_holdout=True)
    out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True); allres = {}
    for st in a.studies:
        rng = np.random.default_rng(11)
        gens = {}
        for cell in ('ltn_mlpdec', 'ltn_nodec', 'dtm_mlpdec', 'dm_mlpdec'):
            run = ROOT / f'outputs/hsingle/s0/{st}/hs_{st}_{cell}'
            model, bundle, _, _, _, test = ecf.load_run(run, OrderedDict(), args, logging.getLogger('x'))
            gens[f'vae_{cell}'] = model
        test = np.asarray(test, bool)
        C = bundle['dataset'].counts.numpy().astype(np.float64)
        left, parent = bundle['left_mask'].numpy(), bundle['parent_mask'].numpy()
        res = {}
        for split, rows in (('train', ~test), ('test', test)):
            real = C[rows]; n = len(real); res[split] = {}
            # Gibbs LTN: one posterior draw (mu, Omega) per replicate dataset
            fs = sorted((ROOT / a.gibbs_root / 's0' / st).glob('chain*.npz'))
            mu = np.concatenate([np.load(f)['mu'] for f in fs]).astype(float)
            Om = np.concatenate([np.load(f)['Omega'] for f in fs]).astype(float)
            reps = []
            for j in rng.choice(len(mu), R, replace=len(mu) < R):
                reps.append(G.generate(dict(mu=mu[j:j + 1], Omega=Om[j:j + 1]), n, DEPTH, left, parent, rng))
            res[split]['gibbs_ltn'] = check(real, np.stack(reps))
            # Bayesian DTM
            dd = np.load(ROOT / f'outputs/dtm_bayes_single/s0/{st}/draws.npz')['chains'].astype(float)
            dd = dd.reshape(-1, *dd.shape[2:])
            reps = [D.generate(dd[j:j + 1], n, DEPTH, left, parent, rng) for j in rng.choice(len(dd), R)]
            res[split]['bayes_dtm'] = check(real, np.stack(reps))
            # VAE fits (point estimates): replicate datasets from the generator
            for name, model in gens.items():
                with torch.no_grad():
                    reps = [model.generate(0, n, return_counts=True, depth=DEPTH)[1].numpy() for _ in range(R)]
                res[split][name] = check(real, np.stack(reps))
            for k, v in res[split].items():
                print(f'{st:20s} {split:5s} {k:16s} ' + ' '.join(f'{m} {x:.3f}' for m, x in v.items()), flush=True)
        allres[st] = res
        (out / f'{st}.json').write_text(json.dumps(res, indent=1) + '\n')


if __name__ == '__main__':
    main()
