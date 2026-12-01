#!/usr/bin/env python
"""LTN with a pseudocount on absent taxa (zero_pseudocount), healthy cohort.

Base: the full-healthy factorial's study-conditioned neural LTN (same data,
split, prior, decoder). Arms: c = 0 (control), 0.05, 0.5 reads per absent taxon
in the likelihood target only. The epoch cap is raised 600 -> 3000 for every
arm (4/5 of the original LTN fits hit 600), so the control isolates the cap.
"""
import csv, json
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
rows = []
for seed in range(5):
    base = json.loads((ROOT / f'configs/treevae/full_healthy_factorial/cmd/s{seed}__healthy_ltn_studyon_neural.json').read_text())
    for tag, c in [('pc0', 0.0), ('pc0p05', 0.05), ('pc0p5', 0.5)]:
        cfg = dict(base, zero_pseudocount=c, epochs=3000,
                   out_dir=f'outputs/pseudocount/s{seed}/healthy_ltn_{tag}')
        cfg.pop('_healthy_factorial', None)
        cfg['_pseudocount'] = dict(pseudocount=c, base=f'full_healthy_factorial s{seed} ltn study-on neural', epochs=3000)
        path = ROOT / f'configs/treevae/pseudocount/s{seed}__healthy_ltn_{tag}.json'
        path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(cfg, indent=2) + '\n')
        rows.append(dict(config=str(path.relative_to(ROOT)), run_dir=cfg['out_dir'], seed=seed, arm=tag, pseudocount=c))
with (ROOT / 'experiments/pseudocount_runs.tsv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t', lineterminator='\n'); w.writeheader(); w.writerows(rows)
print(len(rows), 'configs')
