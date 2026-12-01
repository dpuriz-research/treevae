#!/usr/bin/env python
"""How much does the debiased CLR covariance error depend on the zero handling?

CLR needs every part positive, so zeros must be replaced before the log. Every
covariance score on disk clips each part at 1e-6 (eval_metrics.clr, "clip").
This rescoring varies that choice on the full healthy cohort, using the SAME
prior draws, real held-out rows and reference rows as cov_debiased.py's prior
mode (same seeds, same order), so the clip-1e-6 arm must reproduce each run's
metrics_covd_pc_prior.json clr_rel_off exactly -- the script checks that.

Arms: clip at 1e-4, 1e-5, 5e-6 (half a read at 100,000 reads), 1e-6, 1e-7,
1e-8; multiplicative replacement (zeros -> eps, observed parts rescaled to keep
the row summing to 1) at 1e-5 and 1e-6. Reported per arm: the off-diagonal error
for the model, for real training rows (should be ~0) and for column-shuffled
training rows (no dependence, should be ~1).

    python experiments/clr_eps_sensitivity.py --task <i> --n-tasks 5
Writes outputs/_audit/clr_eps_sensitivity/<model>_s<seed>.json
"""
from __future__ import annotations

import argparse, json, logging, sys
from collections import OrderedDict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'experiments')]
import cov_debiased as cd  # noqa: E402

ARMS = [('clip', 1e-4), ('clip', 1e-5), ('clip', 5e-6), ('clip', 1e-6), ('clip', 1e-7), ('clip', 1e-8),
        ('multiplicative', 1e-5), ('multiplicative', 1e-6)]
MODELS = {'DTM': 'outputs/full_healthy_factorial/s{s}/healthy_dtm_studyon_neural',
          'DM': 'outputs/full_healthy_factorial/s{s}/healthy_dm_studyon_neural',
          'LTN_beta1': 'outputs/full_healthy_factorial/s{s}/healthy_ltn_studyon_neural',
          'LTN_1000to1': 'outputs/beta/s{s}/healthy_ltn_anneal1000',
          'LTN_const1000': 'outputs/beta/s{s}/healthy_ltn_beta1000_ladder'}
OUT = ROOT / 'outputs/_audit/clr_eps_sensitivity'


def arm_name(zr, eps):
    return f'{zr}_{eps:g}'


def score_run(run: Path, cache, log):
    import torch
    import evaluate_cov_frobenius as ecf
    from treevae.eval_metrics import clr
    args = argparse.Namespace(tail_temp=1.0, tail_cutoff=1e-3, min_batch_n=cd.MIN_BATCH_N, require_holdout=True)
    model, bundle, batches, _, cfg, test = ecf.load_run(run, cache, args, log)
    counts, st = bundle['dataset'].counts, bundle['dataset'].b_n
    s = st.numpy()
    rng = np.random.default_rng(cd.SEED)          # cov_debiased.score's shuffling stream
    sums = {arm_name(*a): {k: [] for k in ('d2', 'n2', 'train', 'shuf')} for a in ARMS}
    for b in batches:
        idx = np.flatnonzero((s == b) & test)
        real = cd._props(counts[idx])
        torch.manual_seed(cd.SEED + int(b))
        with torch.no_grad():
            _, g = model.generate(batch_id=int(b), n=max(len(idx), cd.GEN_FLOOR), mode='prior', return_counts=True)
        gen = cd._props(g)
        tr = cd._props(counts[np.flatnonzero((s == b) & ~test)])
        sh = np.stack([rng.permutation(tr[:, k]) for k in range(tr.shape[1])], 1)
        sh = sh / np.clip(sh.sum(1, keepdims=True), 1e-12, None)
        for zr, eps in ARMS:
            f = lambda P: clr(P, eps=eps, zero_replace=zr).astype(np.float64)
            X = f(real)
            t = cd.debiased_terms(X, f(gen))
            a = sums[arm_name(zr, eps)]
            a['d2'].append(t['d2_off']); a['n2'].append(t['n2_off'])
            a['train'].append(cd.debiased_terms(X, f(tr))['d2_off'])
            a['shuf'].append(cd.debiased_terms(X, f(sh))['d2_off'])
    out = {}
    for name, a in sums.items():
        n2 = np.mean(a['n2'])
        out[name] = dict(model=float(np.mean(a['d2']) / n2), ref_train=float(np.mean(a['train']) / n2),
                         ref_shuffled=float(np.mean(a['shuf']) / n2))
    return out, len(batches)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', type=int, default=0); ap.add_argument('--n-tasks', type=int, default=5)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(1)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    log = logging.getLogger('clr_eps')
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(m, s) for s in range(5) for m in MODELS]
    cache, failed = OrderedDict(), 0
    for m, s in jobs[a.task::a.n_tasks]:
        run = ROOT / MODELS[m].format(s=s)
        dest = OUT / f'{m}_s{s}.json'
        if dest.exists():
            continue
        try:
            res, nb = score_run(run, cache, log)
        except Exception as e:
            failed += 1; log.exception(f'FAILED {run}: {e}'); continue
        stored = json.loads((run / 'metrics_covd_pc_prior.json').read_text())['clr_rel_off']
        check = res[arm_name('clip', 1e-6)]['model']
        assert abs(check - stored) < 1e-9, f'{run}: clip 1e-6 gives {check}, stored {stored}'
        dest.write_text(json.dumps({'model': m, 'seed': s, 'run_dir': str(run.relative_to(ROOT)), 'n_batches': nb,
                                    'reproduces_stored_clip_1e-6': True, 'arms': res}, indent=1) + '\n')
        log.info(f'ok {m} s{s}: ' + ', '.join(f"{k} {v['model']:.3f}" for k, v in res.items()))
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
