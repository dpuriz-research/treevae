#!/usr/bin/env python
"""Hide or restore the full Sigma(z) rows of the held-out hetero table.

Their HMC cells are pending (refit with hetero_f64, gen_hmc_missing.py). --hide
saves the table as it is, then comments out each "full / Sigma(z)" row and the
rule line above it, drops the n.t. caption note, and removes the bold marks on
the matching "full / constant" rows (they were the better of a pair that is no
longer shown). --restore puts the saved table back, after which
patch_hmc_hetero_cells.py fills the HMC cells.

    python experiments/toggle_hetero_full_rows.py --hide | --restore
"""
import argparse, re, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TABLE = ROOT / 'overleaf_upload/thesis/thesis_assets/holdout/sec331_hetero_status.tex'
SAVED = ROOT / 'outputs/_audit/sec331_hetero_status.with_full_rows.tex'
MARK = '%PENDING-HMC '
SIGMA = r'$\Sigma(\bm z_n)$'
NOTE = (r' n.t.: the full \(\bm\Sigma(\bm z_n)\) does not train on HMC (its covariance becomes '
        r'singular within the first epochs, for every seed).')


def hide():
    text = TABLE.read_text()
    if MARK in text:
        raise SystemExit('already hidden')
    SAVED.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(TABLE, SAVED)
    lines = text.split('\n')
    n = 0
    for i, line in enumerate(lines):
        if re.match(rf'(LN|LTN) & full & {re.escape(SIGMA)} &', line):
            assert lines[i - 1].startswith(r'\arrayrulecolor'), lines[i - 1][:40]
            const = lines[i - 2]
            assert re.match(r'(LN|LTN) & full & constant &', const), const[:40]
            lines[i - 2] = re.sub(r'\\best\{([^}]*)\}', r'\1', const)
            lines[i - 1], lines[i] = MARK + lines[i - 1], MARK + line
            n += 1
    out = '\n'.join(lines)
    if NOTE in out:
        out = out.replace(NOTE, '')
    TABLE.write_text(out)
    print(f'hid {n} rows; saved the full table to {SAVED.relative_to(ROOT)}')


def restore():
    if not SAVED.exists():
        raise SystemExit(f'no saved table at {SAVED}')
    shutil.copy2(SAVED, TABLE)
    print('restored', TABLE.relative_to(ROOT))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--hide', action='store_true'); g.add_argument('--restore', action='store_true')
    a = ap.parse_args()
    hide() if a.hide else restore()
