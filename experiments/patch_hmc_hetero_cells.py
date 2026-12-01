#!/usr/bin/env python
"""Fill the HMC full Sigma(z) cells (LN, LTN) of the held-out hetero table.

Those two cells did not train in single precision; gen_hmc_missing.py refits
them with hetero_f64 (the same KL in double precision). Scored by the thesis's
own held-out scorers and averaged over five seeds (holdout_score.sbatch
MODE=score/aggregate into outputs/hmc_missing/_mean). Each of the table's four
metric blocks gets its cell formatted as render_current_ch3_tables.py does it
(generation / reconstruction, seed mean with a 95% t half-width), and the bold
minimum of the HMC column is recomputed within each constant / Sigma(z) pair.
The caption's "n.t." note is replaced by a note on the precision.

    python experiments/patch_hmc_hetero_cells.py [--dry-run]
"""
import argparse, glob, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'experiments'))
import table_metrics as tm

TABLE = ROOT / 'overleaf_upload/thesis/thesis_assets/holdout/sec331_hetero_status.tex'
MEAN = 'outputs/hmc_missing/_mean'
BLOCKS = [('Bray--Curtis', 'gen_bray_curtis', 'gt_bray_curtis', 4),
          ('Richness RMSE', 'gen_richness_rmse', 'gt_richness_rmse', 2),
          ('Off-diagonal covariance', 'gen_cov_offdiag', 'gt_cov_offdiag', 4),
          ('MMD', 'gen_mmd2_clr', 'gt_mmd2_clr', 4)]
CELLS = {'LN': 'hmc_qc_ln_full_het', 'LTN': 'hmc_qc_ltn_full_het'}
SIGMA = r'$\Sigma(\bm z_n)$'
OLD_NOTE = (r' n.t.: the full \(\bm\Sigma(\bm z_n)\) does not train on HMC (its covariance becomes '
            r'singular within the first epochs, for every seed).')
NEW_NOTE = (r' On HMC the full \(\bm\Sigma(\bm z_n)\) is fitted with its KL computed in double precision; '
            r'in single precision it fails within the first epochs.')


def load_means(cell):
    row = {}
    for stem in ('metrics_paper', 'metrics_cov', 'metrics_mmd'):          # seed means drop _test
        hits = glob.glob(str(ROOT / MEAN / '**' / cell / f'{stem}.json'), recursive=True)
        if len(hits) != 1:
            raise SystemExit(f'{cell} {stem}: expected one seed-mean file, found {hits}')
        d = json.loads(Path(hits[0]).read_text())
        if int(d.get('n_seeds', 0)) != 5:
            raise SystemExit(f'{hits[0]}: n_seeds={d.get("n_seeds")}, need 5')
        row.update(d)
    return row


def strip_bold(text):
    return re.sub(r'\\best\{([^}]*)\}', r'\1', text)


def mean_of(text):
    return float(strip_bold(text).split('(')[0])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--dry-run', action='store_true'); a = ap.parse_args()
    tm.INTERVALS = True
    rows = {m: load_means(c) for m, c in CELLS.items()}
    lines = TABLE.read_text().split('\n')
    heads = [i for i, l in enumerate(lines) if l.startswith(r'\multicolumn{6}{@{}l}{\textit{')]
    if len(heads) != len(BLOCKS):
        raise SystemExit(f'expected {len(BLOCKS)} metric blocks, found {len(heads)}')
    bounds = list(zip(heads, heads[1:] + [len(lines)]))
    for (title, gkey, pkey, digits), (lo, hi) in zip(BLOCKS, bounds):
        if title not in lines[lo]:
            raise SystemExit(f'block order: expected {title!r} at line {lo + 1}: {lines[lo][:60]}')
        for model, row in rows.items():
            find = lambda structure: [i for i in range(lo, hi)
                                      if lines[i].startswith(f'{model} & full & {structure} &')]
            (ic,), (ih,) = find('constant'), find(SIGMA)
            cc = lines[ic].rstrip().removesuffix('\\\\').rstrip().split(' & ')
            ch = lines[ih].rstrip().removesuffix('\\\\').rstrip().split(' & ')
            if ch[-1].strip() != 'n.t.':
                raise SystemExit(f'{title} {model}: HMC cell already filled: {ch[-1][:50]}')
            new = [tm.value(row, gkey, digits), tm.value(row, pkey, digits)]
            old = [strip_bold(x.strip()) for x in cc[-1].split(' / ')]
            for side in range(2):                                   # lowest mean; ties to constant
                if mean_of(new[side]) < mean_of(old[side]):
                    new[side] = tm.embolden(new[side])
                else:
                    old[side] = tm.embolden(old[side])
            cc[-1], ch[-1] = ' / '.join(old), ' / '.join(new)
            lines[ic], lines[ih] = ' & '.join(cc) + r' \\', ' & '.join(ch) + r' \\'
            print(f'{title:26s} {model:3s}  constant {cc[-1]:40s}  Sigma(z) {ch[-1]}')
    text = '\n'.join(lines)
    if OLD_NOTE not in text:
        raise SystemExit('caption note not found')
    text = text.replace(OLD_NOTE, NEW_NOTE)
    if not a.dry_run:
        TABLE.write_text(text)
        print('patched', TABLE)


if __name__ == '__main__':
    main()
