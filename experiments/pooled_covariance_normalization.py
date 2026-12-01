"""Normalize pooled covariance within seed using sums, before seed summaries."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def pooled_fp(rows):
    """Use the saved held-out reference norms, shared by all decoder arms."""
    rows = list(rows)
    seed = int(rows[0]['seed'])
    path = ROOT / f'outputs/beta_schedules/_scores/b100_to10_h300_d100_s{seed}_prior_per_study.csv'
    with path.open() as stream:
        reference = {int(r['batch']): r for r in csv.DictReader(stream)}
    assert len(rows) == len(reference) == 36
    assert len({int(r['batch']) for r in rows}) == 36
    numerator = denominator = 0.
    for row in rows:
        ref = reference[int(row['batch'])]
        assert int(row['seed']) == seed
        assert int(row['n_test']) == int(ref['n_real'])
        norm = float(ref['real_offdiag_norm'])
        numerator += float(row['F_prop']) * norm
        denominator += norm
    assert denominator > 0
    return numerator / denominator
