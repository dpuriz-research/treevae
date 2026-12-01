#!/usr/bin/env python
"""Validation-row reconstruction for every Gaussian LTN beta schedule.

The schedule is chosen as the lowest validation prior Bray-Curtis among
schedules whose reconstruction stays within 1.5x the beta=1 baseline. Both
quantities must come from validation rows, never test rows, so this scores
reconstruction on exactly the validation subset score_thesis_completion.py
uses for prior Bray-Curtis (the training run's own random_split, recreated
from the non-test rows and train_seed), with the test protocol of
cov_debiased.py: per study up to 300 rows, 10 posterior draws each, paired
Bray-Curtis averaged over rows, then equal weight over studies.

    python experiments/score_beta_validation_recon.py --task i --tasks n
Writes <run>/metrics_beta_validation_recon.json.
"""
import argparse, hashlib, json, logging, sys
from collections import OrderedDict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'experiments')]
from thesis_completion_data import atomic_json, beta_cases  # noqa: E402

POST_CAP, POST_DRAWS, SEED = 300, 10, 7000


def validation_recon(run, cache):
    import torch
    import evaluate_cov_frobenius as C
    args = argparse.Namespace(tail_temp=1., tail_cutoff=.001, min_batch_n=4, require_holdout=True)
    m, b, batches, _, cfg, test = C.load_run(run, cache, args, logging.getLogger('val_recon'))
    non_test = np.flatnonzero(~test); n_val = int(len(non_test) * cfg['val_frac'])
    generator = torch.Generator().manual_seed(cfg.get('train_seed', cfg['seed']))
    permutation = torch.randperm(len(non_test), generator=generator).numpy()
    idx = non_test[permutation[len(non_test) - n_val:]]
    assert not test[idx].any()
    counts, st = b['dataset'].counts, b['dataset'].b_n
    study = st.numpy(); rng = np.random.default_rng(SEED); rows = []
    for bid in np.unique(study[idx]):
        sel = idx[study[idx] == bid]
        if len(sel) < 4:
            continue
        if len(sel) > POST_CAP:
            sel = np.sort(rng.choice(sel, POST_CAP, replace=False))
        real = counts[sel].numpy().astype(float); real /= real.sum(1, keepdims=True)
        torch.manual_seed(SEED + int(bid))
        with torch.no_grad():
            rep = m.reconstruct_predictive(counts[sel], st[sel], n_rep=POST_DRAWS, cov_free=False)
        rep = rep.numpy().astype(float); rep /= rep.sum(-1, keepdims=True)
        rows.append(dict(study=int(bid), n=len(sel), bc_paired=float((0.5 * np.abs(rep - real[None]).sum(-1)).mean())))
    ids = np.asarray(b['metadata'].index).astype(str)
    return dict(eval_split='validation', measure='paired Bray-Curtis, 10 posterior draws per row, cap 300 rows/study',
                n_studies=len(rows), bc_paired=float(np.mean([r['bc_paired'] for r in rows])),
                validation_ids_sha1=hashlib.sha1('\n'.join(sorted(ids[idx])).encode()).hexdigest(), per_study=rows)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--task', type=int, default=0); ap.add_argument('--tasks', type=int, default=1)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(1)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    runs = sorted({r['run_dir'] for r in beta_cases() if r['family'] == 'ltn' and r['prior'] == 'gaussian'})
    cache, failed = OrderedDict(), 0
    for rd in runs[a.task::a.tasks]:
        run = ROOT / rd; dest = run / 'metrics_beta_validation_recon.json'
        if dest.exists() or not (run / 'best_model.pt').exists():
            continue
        try:
            res = validation_recon(run, cache)
            val = run / 'metrics_beta_validation.json'
            if val.exists():
                assert json.loads(val.read_text())['validation_ids_sha1'] == res['validation_ids_sha1'], 'validation rows differ'
            atomic_json(dest, res); logging.info(f'ok {rd} {res["bc_paired"]:.4f}')
        except Exception as e:
            failed += 1; logging.exception(f'FAILED {rd}: {e}')
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
