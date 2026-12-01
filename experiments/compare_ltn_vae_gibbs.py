#!/usr/bin/env python
"""Real held-out samples vs generations from the study-conditioned VAE models
(the joint 36-study healthy fit, conditioned on the study) and from the
single-study Polya-Gamma Gibbs LTN, study by study.

Real rows: each model is scored against ITS OWN held-out rows of the study. The
joint and per-study splits are independent random 70/30 splits (about 30% of one
split's test rows are test rows of the other), so scoring both against one set
would score a model on rows it trained on. The VAE models therefore use the joint
fit's held-out rows of the study and the Gibbs LTN its per-study split's, each
with its own training rows as the floor. Per study and source (500 draws):
  bc        Bray-Curtis energy vs real (0 = matches)
  richness  taxa detected per sample (real shown alongside)
  cov_off   debiased CLR off-diagonal covariance error (0 = real, 1 = no covariance)
  var       debiased CLR per-taxon variance error
  spread    mean pairwise Bray-Curtis within the source / within real
  avg_bc    Bray-Curtis between average generated and average real composition
  prev_r    correlation of per-taxon detection rates with real
  absent    share of (sample, taxon) zero counts, real shown alongside

    python experiments/compare_ltn_vae_gibbs.py [--gibbs-root outputs/ltn_gibbs_single]
"""
import argparse, json, logging, sys, time
from collections import OrderedDict
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'experiments')]
import evaluate_cov_frobenius as ecf  # noqa: E402
import cov_debiased as cd  # noqa: E402
from evaluate_paper_metrics import bray_curtis, energy_distance  # noqa: E402
from treevae import ltn_gibbs as G  # noqa: E402
from compare_single_study_methods import ltn_generate

STUDIES = ['HMP_2012', 'QinJ_2012', 'MehtaRS_2018', 'SchirmerM_2016', 'ZeeviD_2015', 'LifeLinesDeep_2016']
JOINT = {'VAE LTN (study-conditioned)': 'ltn', 'VAE DM (study-conditioned)': 'dm', 'VAE DTM (study-conditioned)': 'dtm'}


def spread(X, rng, k=200):
    if len(X) > k:
        X = X[rng.choice(len(X), k, replace=False)]
    d = 0.5 * np.abs(X[:, None, :] - X[None, :, :]).sum(-1)
    return d[np.triu_indices(len(X), 1)].mean()


def metrics(real, gen, rng):
    t = cd.debiased_terms(cd.to_space(real, 'clr'), cd.to_space(gen, 'clr'))
    pr, pg = (real > 0).mean(0), (gen > 0).mean(0)
    f=ecf.cov_terms(real,gen,floor=True)
    return dict(F=f['offdiag_rel'],F_reference=f['offdiag_floor_rel'],bc=energy_distance(real, gen, bray_curtis, 500, np.random.default_rng(7000)),
                richness=float((gen > 0).sum(1).mean()), cov_off=t['d2_off'] / t['n2_off'], var=t['d2_diag'] / t['n2_diag'],
                spread=spread(gen, rng) / spread(real, rng), avg_bc=float(0.5 * np.abs(real.mean(0) - gen.mean(0)).sum()),
                prev_r=float(np.corrcoef(pr, pg)[0, 1]), absent=float((gen == 0).mean()))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--gibbs-root', default='outputs/ltn_gibbs_single')
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--out', default='outputs/compare_ltn_vae_gibbs/results.json')
    a = ap.parse_args(); torch.set_num_threads(4)
    args = argparse.Namespace(tail_temp=1.0, tail_cutoff=1e-3, min_batch_n=15, require_holdout=True)
    joint = {}
    cache = OrderedDict()
    for lab, fam in JOINT.items():
        m, b, batches, _, cfg, test = ecf.load_run(ROOT / f'outputs/full_healthy_factorial/s{a.seed}/healthy_{fam}_studyon_neural',
                                                   cache, args, logging.getLogger('x'))
        joint[lab] = (m, b, test)
    jb, jtest = joint['VAE LTN (study-conditioned)'][1], joint['VAE LTN (study-conditioned)'][2]
    jmeta = jb['metadata']; jst = jb['dataset'].b_n.numpy(); jtaxa = list(jb['taxa'])
    col = 'study_name'
    out = {}
    for study in STUDIES:
        sm, sb, _, _, scfg, stest = ecf.load_run(ROOT / f'outputs/hsingle/s{a.seed}/{study}/hs_{study}_ltn_mlpdec', OrderedDict(),
                                                 args, logging.getLogger('x'))
        assert list(sb['taxa']) == jtaxa, 'taxa differ between the per-study and joint bundles'
        C = sb['dataset'].counts.numpy().astype(np.float64); P = C / C.sum(1, keepdims=True)
        real = P[stest]; depth = float(C[0].sum())
        ids_single = set(map(str, np.asarray(sb['metadata'].index)[stest]))
        jrows = np.asarray(jmeta[col]) == study
        bid = int(np.unique(jst[jrows])[0])
        ids_joint = set(map(str, np.asarray(jmeta.index)[jrows & jtest]))
        rng = np.random.default_rng(11)
        res = dict(n_test=int(stest.sum()), same_heldout_samples=ids_single == ids_joint,
                   heldout_overlap=len(ids_single & ids_joint) / max(len(ids_single), 1),
                   real_per_study=dict(richness=float((real > 0).sum(1).mean()), absent=float((real == 0).mean())))
        JC = jb['dataset'].counts.numpy().astype(np.float64); JP = JC / JC.sum(1, keepdims=True)
        jreal, jtrain = JP[jrows & jtest], JP[jrows & ~jtest]
        res['real (joint split)'] = dict(n_test=int(len(jreal)), richness=float((jreal > 0).sum(1).mean()), absent=float((jreal == 0).mean()))
        for lab, (m, b, _) in joint.items():
            torch.manual_seed(9300)
            with torch.no_grad():
                _, g = m.generate(batch_id=bid, n=500, mode='prior', return_counts=True)
            g = g.numpy(); res[lab] = metrics(jreal, g / g.sum(1, keepdims=True), rng)
        res['real training rows (joint split)'] = metrics(jreal, jtrain, rng)
        chains = [np.load(p) for p in sorted((ROOT / a.gibbs_root / f's{a.seed}' / study).glob('chain*.npz'))]
        draws = dict(mu=np.concatenate([c['mu'] for c in chains]).astype(np.float64),
                     Omega=np.concatenate([c['Omega'] for c in chains]).astype(np.float64))
        g = ltn_generate(draws, 500, int(depth), sb['left_mask'].numpy(), sb['parent_mask'].numpy(), rng)
        res['Gibbs LTN (single study)'] = metrics(real, g / g.sum(1, keepdims=True), rng)
        tr = P[~stest]; res['real training rows (per-study split)'] = metrics(real, tr, rng)
        out[study] = res
        print(study, json.dumps({k: (v if not isinstance(v, dict) else {kk: round(vv, 3) for kk, vv in v.items()}) for k, v in res.items()}), flush=True)
    Path(ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / a.out).write_text(json.dumps(out, indent=1) + '\n')


if __name__ == '__main__':
    main()
