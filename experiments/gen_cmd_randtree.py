#!/usr/bin/env python
"""Matched LTN phylogeny versus randomized tip labels; prior-generation test.

Four cMD cohorts, five paired split/training seeds, one independent label
permutation per seed. Preserves topology, split sizes, and node branch lengths.
Uses each cohort's pre-existing Table-3 LTN specification without retuning.
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'experiments'))
from gen_cmd_uncond import TABLE3
from treevae.loader import bundle_signature


def main():
    rows = []
    for cohort, cells in TABLE3.items():
        stem = next(s for s in cells if s.startswith('ltn_'))
        source = f'configs/treevae/sec331_100k/cmd/{cohort}_{stem}.json'
        template = json.loads((ROOT / source).read_text())
        for seed in range(5):
            for arm in ('phylo', 'random'):
                name = f'{cohort}_ltn_{arm}'
                run = f'outputs/randtree/s{seed}/{cohort}/{name}'
                cfg = dict(template, out_dir=run, train_seed=seed,
                           holdout={'test_frac': 0.3, 'seed': seed},
                           shuffle_tree_tips=arm == 'random', tree_seed=10000 + seed,
                           gen_direct_compositions=False,
                           _randtree={'arm': arm, 'source_config': source,
                                      'randomization': 'tip_labels_only'},
                           _comment='Matched LTN phylogeny/randomized-label prior-generation control.')
                assert cfg['model'] == 'tree' and cfg['psi_dist'] == 'legacy'
                path = f'configs/treevae/randtree/cmd/s{seed}__{name}.json'
                (ROOT / path).parent.mkdir(parents=True, exist_ok=True)
                (ROOT / path).write_text(json.dumps(cfg, indent=2) + '\n')
                bundle = hashlib.sha1(bundle_signature(cfg).encode()).hexdigest()[:10]
                rows.append([run, bundle, path, f'randtree,{cohort},{arm}', seed,
                             f'outputs/randtree/{cohort}/{name}', f'{cohort}/{arm}'])
    with (ROOT / 'experiments/randtree_runs.tsv').open('w') as fh:
        writer = csv.writer(fh, delimiter='\t', lineterminator='\n')
        writer.writerow(['run_dir', 'bundle', 'config', 'tags', 'seed', 'source_run_dir', 'arm'])
        writer.writerows(rows)
    print(f'Wrote {len(rows)} configs: 4 cohorts x 5 paired seeds x 2 trees')


if __name__ == '__main__':
    main()
