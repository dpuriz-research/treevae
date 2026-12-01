#!/usr/bin/env python
"""Fill the one HMC cell of the held-out latent-prior table that was never run.

PLN with the Dirichlet VampPrior on hmc_qc (gen_hmc_missing.py), scored by the
thesis's own held-out scorers and averaged over five seeds
(holdout_score.sbatch MODE=score/aggregate into outputs/hmc_missing/_mean).
The cell is formatted exactly as render_current_ch3_tables.py does it (four
lines: Bray-Curtis, richness RMSE, covariance F, MMD^2; generation /
reconstruction; seed mean with a 95% t half-width), and the bold minima of the
HMC column are recomputed within PLN's Dirichlet-prior group.

    python experiments/patch_hmc_prior_cell.py [--dry-run]
"""
import argparse, glob, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'experiments'))
import table_metrics as tm

TABLE = ROOT / 'overleaf_upload/thesis/thesis_assets/holdout/sec331_prior_status.tex'
MEAN = 'outputs/hmc_missing/_mean'
LINES = [('gen_bray_curtis', 'gt_bray_curtis', 4), ('gen_richness_rmse', 'gt_richness_rmse', 2),
         ('gen_cov_offdiag', 'gt_cov_offdiag', 4), ('gen_mmd2_clr', 'gt_mmd2_clr', 4)]
GROUP = ('fixed Dirichlet ($L=10$)', 'Dirichlet prior ($L=10$)', 'Dirichlet Vamp ($K=100$)')
TARGET = 'Dirichlet Vamp ($K=100$)'


def load_means():
    row = {}
    for stem in ('metrics_paper', 'metrics_cov', 'metrics_mmd'):      # seed means drop _test
        hits = glob.glob(str(ROOT / MEAN / '**' / 'hmc_qc_pln_uvampdir10' / f'{stem}.json'), recursive=True)
        if len(hits) != 1:
            raise SystemExit(f'{stem}: expected one seed-mean file, found {hits}')
        d = json.loads(Path(hits[0]).read_text())
        if int(d.get('n_seeds', 0)) != 5:
            raise SystemExit(f'{hits[0]}: n_seeds={d.get("n_seeds")}, need 5')
        row.update(d)
    return row


def entry(row, key, digits):
    tm.INTERVALS = True
    return tm.value(row, key, digits)


def parse(cell):
    inner = cell.strip()[len(r'\shortstack{'):-1]
    out = []
    for line in inner.split('\\\\'):
        out.append([e.strip() for e in line.split(' / ')])
    return out


def mean_of(text):
    return float(re.sub(r'\\best\{([^}]*)\}', r'\1', text).split('(')[0])


def strip_bold(text):
    return re.sub(r'\\best\{([^}]*)\}', r'\1', text)


def render(lines):
    return r'\shortstack{' + '\\\\'.join(f'{a} / {b}' for a, b in lines) + '}'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--dry-run', action='store_true'); a = ap.parse_args()
    row = load_means()
    new = [[entry(row, g, d), entry(row, p, d)] for g, p, d in LINES]
    text = TABLE.read_text().split('\n')
    pln = [i for i, l in enumerate(text) if l.startswith(r'\shortstack[l]{PLN\vphantom')]
    group = {}
    for i in pln:
        cells = text[i].rstrip().rstrip('\\').rstrip().split(' & ')
        label = re.sub(r'\\vphantom\{0/\}|\\\\|\\shortstack\[l\]\{|\}', '', cells[1]).strip()
        if label in GROUP:
            group[label] = (i, cells)
    if set(group) != set(GROUP):
        raise SystemExit(f'PLN Dirichlet group rows not found: {sorted(group)}')
    i, cells = group[TARGET]
    if cells[-1].strip() != '---':
        raise SystemExit(f'target cell already filled: {cells[-1][:60]}')
    cols = {lab: (parse(c[-1]) if lab != TARGET else new) for lab, (_, c) in group.items()}
    for k in range(4):
        for side in range(2):
            best = min(cols, key=lambda lab: mean_of(cols[lab][k][side]))
            for lab in cols:
                t = strip_bold(cols[lab][k][side])
                cols[lab][k][side] = tm.embolden(t) if lab == best else t
    for lab, (j, c) in group.items():
        c = list(c); c[-1] = render(cols[lab])
        text[j] = ' & '.join(c) + r' \\'
    print('new HMC cell:', render(cols[TARGET]))
    if not a.dry_run:
        TABLE.write_text('\n'.join(text))
        print('patched', TABLE)


if __name__ == '__main__':
    main()
