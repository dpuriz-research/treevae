#!/usr/bin/env python
"""Prepare direct-composition evaluation twins of the detdec checkpoints.

No fitting: weights and embedded holdout splits are preserved. Only generation
changes to return depth-scaled compositions without a count draw. Run this
after detdec training, then SWEEP=directcomp ./experiments/sweep_submit.sh score.
Softmax/tree outputs are generally positive: richness may therefore equal K.
The training objective remains the original count likelihood.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='validate sources without writing')
    args = parser.parse_args()
    with (ROOT / 'experiments/detdec_runs.tsv').open() as fh:
        rows = list(csv.DictReader((line for line in fh if not line.startswith('#')), delimiter='\t'))
    # Refuse partial sweeps before writing anything.
    for row in rows:
        for name in ('best_model.pt', 'holdout_split.json'):
            path = ROOT / row['run_dir'] / name
            if not path.is_file():
                raise FileNotFoundError(path)
    if args.check:
        print(f'{len(rows)} source checkpoints and holdout sidecars available')
        return
    import torch
    prepared = []
    for row in rows:
        source = ROOT / row['run_dir']
        run = row['run_dir'].replace('outputs/detdec/', 'outputs/directcomp/', 1)
        target = ROOT / run
        cfg_path = row['config'].replace('/detdec/', '/directcomp/', 1)
        ckpt = torch.load(source / 'best_model.pt', map_location='cpu', weights_only=False)
        cfg = dict(ckpt['config'], gen_direct_compositions=True, out_dir=run,
                   _directcomp_source=row['run_dir'])
        cfg['_comment'] = 'Direct network compositions; identical detdec weights and holdout split.'
        ckpt['config'] = cfg
        target.mkdir(parents=True, exist_ok=True)
        temporary = target / 'best_model.pt.tmp'
        torch.save(ckpt, temporary)
        temporary.replace(target / 'best_model.pt')
        (target / 'holdout_split.json').write_bytes((source / 'holdout_split.json').read_bytes())
        path = ROOT / cfg_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cfg, indent=2) + '\n')
        prepared.append(dict(row, run_dir=run, config=cfg_path,
                             tags=row['tags'].replace('detdec', 'directcomp'),
                             source_run_dir=row['source_run_dir'].replace('outputs/detdec/', 'outputs/directcomp/', 1),
                             arm=row['arm'].replace('detdec', 'directcomp')))
    with (ROOT / 'experiments/directcomp_runs.tsv').open('w') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(prepared)
    print(f'Prepared {len(prepared)} direct-composition evaluation twins; no retraining')


if __name__ == '__main__':
    main()
