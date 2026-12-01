#!/usr/bin/env python
"""Score existing pooled checkpoints using Table 8's prior-generation metrics."""
import argparse
import hashlib
import json
import logging
from collections import OrderedDict
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist
from scipy.stats import t

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'experiments')]
from evaluate_cov_frobenius import load_run, cov_terms
from evaluate_paper_metrics import energy_distance

OUT = ROOT / 'outputs/thesis_caption_pooled_update_20261111'
ASSETS = ROOT / 'overleaf_upload/thesis/thesis_assets'
METRICS = ['bc', 'richness', 'F_prop']


def collect(add_beta2=False):
    torch.set_num_threads(4)
    cache = OrderedDict()
    records = []
    if add_beta2:
        baseline = pd.read_csv(OUT/'pooled_decoders_per_study_seed.csv')
        if 'beta' not in baseline:
            baseline['beta'] = 1
        records = baseline[baseline.beta == 1].to_dict('records')
    references = {}
    args = argparse.Namespace(tail_temp=1., tail_cutoff=.001,
                              min_batch_n=4, require_holdout=True)
    for seed in range(3):
        choices = [('ltn', 'mlp', 2)] if add_beta2 else [
            ('dtm', 'mlp', 1), ('dtm', 'none', 1), ('ltn', 'mlp', 1),
            ('ltn', 'none', 1), ('ltn', 'mlp', 2)]
        for family, decoder, beta in choices:
            arm = 'neural' if decoder == 'mlp' else 'nonneural'
            run = ROOT / (f'outputs/beta/s{seed}/healthy_ltn_beta2' if beta == 2 else
                f'outputs/full_healthy_factorial/s{seed}/healthy_{family}_studyon_{arm}')
            model, bundle, batches, _, cfg, test = load_run(
                run, cache, args, logging.getLogger('pooled-decoders'))
            assert cfg['decoder'] == decoder and cfg['beta'] == beta
            assert not cfg['unconditional_sn'] and len(batches) == 36
            labels = bundle['dataset'].b_n.numpy()
            ids = np.asarray(bundle['metadata'].index).astype(str)
            for batch in batches:
                idx = np.flatnonzero(test & (labels == batch))
                counts = bundle['dataset'].counts[idx].numpy().astype(float)
                assert counts.shape[1] == 137 and np.all(counts.sum(1) == 100000)
                digest = hashlib.sha256('\n'.join(ids[idx]).encode() + counts.tobytes()).hexdigest()
                key = (seed, batch)
                assert references.setdefault(key, digest) == digest
                if add_beta2:
                    old = [r for r in records if r['seed'] == seed and r['batch'] == batch]
                    assert old and all(r['test_counts_sha256'] == digest for r in old)
                real = counts / counts.sum(1, keepdims=True)
                # Same predictive sample size and random seed as Table 8.
                torch.manual_seed(7000)
                with torch.inference_mode():
                    generated = model.generate(batch_id=batch, n=500, mode='prior', return_counts=True)[1].numpy()
                assert generated.shape == (500, 137) and np.all(generated.sum(1) == 100000)
                gen = generated / generated.sum(1, keepdims=True)
                # For compositions BC equals half the city-block distance.
                bc = energy_distance(real, gen, lambda a, b: .5 * cdist(a, b, 'cityblock'),
                                     500, np.random.default_rng(7000))
                records.append(dict(seed=seed, family=family, decoder=decoder, beta=beta,
                    batch=batch, n_test=len(idx), test_counts_sha256=digest,
                    run_dir=str(run.relative_to(ROOT)),
                    checkpoint_mtime_ns=(run/'best_model.pt').stat().st_mtime_ns,
                    bc=bc, richness=abs((real > 0).sum(1).mean() - (gen > 0).sum(1).mean()),
                    F_prop=cov_terms(real, gen, False)['offdiag_rel']))
            print(seed, family, decoder, beta, '36 studies scored', flush=True)
    frame = pd.DataFrame(records)
    assert len(frame) == 540 and np.isfinite(frame[METRICS]).all().all()
    OUT.mkdir(exist_ok=True)
    frame.to_csv(OUT/'pooled_decoders_per_study_seed.csv', index=False)
    means = frame.groupby(['seed', 'family', 'decoder', 'beta'])[METRICS].mean().reset_index()
    means.to_csv(OUT/'pooled_decoders_per_seed.csv', index=False)
    (OUT/'pooled_decoders_validation.json').write_text(json.dumps(dict(
        cases=len(frame), seeds=[0, 1, 2], studies=36, n_generated_per_study=500,
        depth=100000, beta=[1, 2], study_conditioning=True,
        identical_test_ids_and_counts_across_arms=True,
        aggregation='Equal-weight study means within seed, then mean and 95% t CI across seeds',
        richness='Absolute error in mean richness within each study, as in Table 8',
        covariance='Plug-in normalized off-diagonal Frobenius distance on proportions, as in Table 8',
        no_refits=True), indent=2)+'\n')
    return means


def render(frame):
    caption = (r'Pooled healthy-cohort prior generation with a neural (MLP) or no mean decoder. '
        r'Equal-weight means over 36 studies; mean $\pm$ 95\% CI over seeds 0--2 on matched held-out samples. '
        r'$\beta$ is the KL weight; $F_p$ is the normalized covariance distance on proportions.')
    lines = [r'\begin{table}[!ht]', r'\centering', r'\scriptsize',
        r'\setlength{\tabcolsep}{3pt}', r'\caption[Pooled models with and without a neural decoder.]{'+caption+'}',
        r'\label{tab:pooled-decoders}', r'\resizebox{0.95\textwidth}{!}{%',
        r'\begin{tabular}{@{}llrrrr@{}}', r'\toprule',
        r'Model & Mean decoder & $\beta$ & BC & Richness & $F_p$ \\', r'\midrule',
        r'\multicolumn{6}{l}{\textit{Healthy cMD (36 studies)}} \\']
    for family, decoder, beta in [('dtm', 'mlp', 1), ('dtm', 'none', 1),
                                  ('ltn', 'mlp', 1), ('ltn', 'none', 1), ('ltn', 'mlp', 2)]:
        g = frame[(frame.family == family) & (frame.decoder == decoder) & (frame.beta == beta)].sort_values('seed')
        assert g.seed.tolist() == [0, 1, 2]
        cells = [family.upper(), 'MLP' if decoder == 'mlp' else 'None', str(beta)]
        for metric, digits in zip(METRICS, [4, 2, 3]):
            values = g[metric].to_numpy()
            hw = t.ppf(.975, 2) * values.std(ddof=1) / np.sqrt(3)
            cells.append(f'{values.mean():.{digits}f}'+r' $\pm$ '+f'{hw:.{digits}f}')
        lines.append(' & '.join(cells)+r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', '}', r'\end{table}']
    (ASSETS/'pooled_decoders.tex').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--reuse', action='store_true')
    parser.add_argument('--add-beta2', action='store_true')
    args = parser.parse_args()
    render(pd.read_csv(OUT/'pooled_decoders_per_seed.csv') if args.reuse else collect(args.add_beta2))
