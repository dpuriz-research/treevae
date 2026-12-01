#!/usr/bin/env python
"""Deck figures: seven studies, each fit alone (no study map).

The four combined4 studies (gen_c4_nodec.py) and LifeLinesDeep / Mehta / Xie
(gen_cmd_nodec.py), identical model settings, neural decoder vs none, plus
two richer-prior LTN comparison rows (gen_richprior.py: learned mixture and
VampPrior, neural decoder only). Every value comes from the debiased covariance
scorer (experiments/cov_debiased.py): prior Bray-Curtis energy and the
off-diagonal CLR covariance error of generation and reconstruction. A cell is
the mean over the seven studies of five-seed means, and stays a dash until
every study has all five seeds scored.
"""
import json
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from build_presentation_figures import ROOT, save

ROWS = [('dm', 'DM'), ('dtm', 'DTM'), ('ln', 'LN'), ('ltn', 'LTN'), ('pln', 'PLN'), ('plntree', 'PLN–Tree'),
        ('ltn_mog10', 'LTN + mixture prior'), ('ltn_vamp', 'LTN + VampPrior')]
STUDIES = {'Vatanen': ('c4nodec', 'c4'), 'HMP': ('c4nodec', 'c4'), 'Yachida': ('c4nodec', 'c4'),
           'JieZ': ('c4nodec', 'c4'), 'LLD': ('nodec', 'hh3'), 'Mehta': ('nodec', 'hh3'), 'Xie': ('nodec', 'hh3')}
DECODERS = [('mlpdec', 'Neural\ndecoder'), ('nodec', 'No\ndecoder')]
MEASURE = 'covd_v1_debiased_unique_pairs'
COV = '(0 = real, 1 = zero covariance)'


def run_dir(seed, ds, row, dec):
    sweep, prefix = STUDIES[ds]
    if row.startswith('ltn_'):
        return ROOT / f'outputs/richprior/single7/s{seed}/{ds}/{prefix}_{ds}_ltn_{row[4:]}'
    return ROOT / f'outputs/{sweep}/s{seed}/{ds}/{prefix}_{ds}_{row}_{dec}_uncond'


def unsupported(row, dec):
    return dec == 'nodec' and (row == 'plntree' or row.startswith('ltn_'))


def study_mean(ds, row, dec, tag, key):
    vals = []
    for seed in range(5):
        t = 'prior' if (tag == 'prior_bc' and row.startswith('ltn_')) else tag
        p = run_dir(seed, ds, row, dec) / f'metrics_covd_{t}.json'
        if not p.exists():
            return None
        d = json.loads(p.read_text())
        if d.get('measure') != MEASURE or key not in d:
            return None
        vals.append(d[key])
    return float(np.mean(vals))


def figure(panels, name, shared=False):
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.6), layout='constrained')
    zs, rows = [], []
    for title, tag, key in panels:
        z = np.full((len(ROWS), len(DECODERS)), np.nan)
        for i, (row, _) in enumerate(ROWS):
            for j, (dec, _) in enumerate(DECODERS):
                if unsupported(row, dec):
                    continue
                v = {ds: study_mean(ds, row, dec, tag, key) for ds in STUDIES}
                rows += [dict(panel=title, row=row, decoder=dec, study=ds, value=x) for ds, x in v.items()]
                if all(x is not None for x in v.values()):
                    z[i, j] = np.mean(list(v.values()))
        zs.append(z)
    pooled = np.concatenate([z[np.isfinite(z)] for z in zs])
    for ax, (title, _, _), z in zip(axes, panels, zs):
        valid = pooled if shared else z[np.isfinite(z)]
        lo, hi = (valid.min(), valid.max()) if len(valid) else (0., 1.)
        norm = Normalize(lo, hi if hi > lo else lo + 1)
        cmap = plt.get_cmap('YlOrRd').copy(); cmap.set_bad('white')
        im = ax.imshow(np.ma.masked_invalid(z), aspect='auto', cmap=cmap, norm=norm)
        ax.set(title=title, xticks=range(2), xticklabels=[d[1] for d in DECODERS],
               yticks=range(len(ROWS)), yticklabels=[r[1] for r in ROWS])
        ax.tick_params(axis='x', labelsize=13); ax.tick_params(axis='y', labelsize=13)
        for i, j in np.ndindex(z.shape):
            lab = 'N/A' if unsupported(ROWS[i][0], DECODERS[j][0]) else '—' if not np.isfinite(z[i, j]) else f'{z[i, j]:.3f}'
            ax.text(j, i, lab, ha='center', va='center', fontsize=12,
                    color='white' if np.isfinite(z[i, j]) and norm(z[i, j]) > .7 else 'black')
        ax.axhline(5.5, color='white', lw=3)
        if len(valid) and (not shared or ax is axes[-1]):
            fig.colorbar(im, ax=ax, fraction=.05, pad=.03)
    save(fig, name, pd.DataFrame(rows))
    print(f'{name}: {sum(r["value"] is not None for r in rows)}/{len(rows)} study-cells complete')


def main():
    figure([('Prior Bray–Curtis ↓', 'prior_bc', 'bc_energy'),
            (f'Prior covariance error ↓\n{COV}', 'prior', 'clr_rel_off')], 'single_study_decoder')
    figure([(f'Generation (prior) covariance error ↓\n{COV}', 'prior', 'clr_rel_off'),
            (f'Reconstruction (posterior) covariance error ↓\n{COV}', 'posterior', 'clr_rel_off')],
           'single_study_prior_posterior_cov', shared=True)


if __name__ == '__main__':
    main()
