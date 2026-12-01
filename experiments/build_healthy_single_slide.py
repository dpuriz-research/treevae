#!/usr/bin/env python
"""Deck figures: every healthy-cohort study fit on its own (gen_healthy_single.py).

Cells are means over the 36 studies of five-seed means, from the debiased
covariance scorer's JSONs (experiments/cov_debiased.py): prior Bray-Curtis
energy, prior and reconstruction off-diagonal CLR covariance error. A cell is
a dash until every study has all five seeds scored.
"""
import json
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from build_presentation_figures import ROOT, save

FAMS = ['dm', 'dtm', 'ln', 'ltn', 'pln', 'plntree', 'ltn_mog10', 'ltn_vamp']
NAMES = ['DM', 'DTM', 'LN', 'LTN', 'PLN', 'PLN–Tree', 'LTN + mixture prior', 'LTN + VampPrior']
DECODERS = [('mlpdec', 'Neural\ndecoder'), ('nodec', 'No\ndecoder')]
STUDIES = json.loads((ROOT / 'assets/healthy_single_meta.json').read_text())['studies']
MEASURE = 'covd_v1_debiased_unique_pairs'


def value(study, fam, dec, tag, key):
    vals = []
    for seed in range(5):
        p = (ROOT / f'outputs/richprior/hsingle/s{seed}/{study}/hs_{study}_ltn_{fam[4:]}/metrics_covd_{tag}.json'
             if fam.startswith('ltn_') else
             ROOT / f'outputs/hsingle/s{seed}/{study}/hs_{study}_{fam}_{dec}/metrics_covd_{tag}.json')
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
        z = np.full((len(FAMS), 2), np.nan)
        for i, fam in enumerate(FAMS):
            for j, (dec, _) in enumerate(DECODERS):
                if dec == 'nodec' and (fam == 'plntree' or fam.startswith('ltn_')):
                    continue
                v = [value(st, fam, dec, tag, key) for st in STUDIES]
                rows += [dict(panel=title, family=fam, decoder=dec, study=st, value=x) for st, x in zip(STUDIES, v)]
                if all(x is not None for x in v):
                    z[i, j] = np.mean(v)
        zs.append(z)
    pooled = np.concatenate([z[np.isfinite(z)] for z in zs])
    for ax, (title, _, key), z in zip(axes, panels, zs):
        valid = pooled if shared else z[np.isfinite(z)]
        lo, hi = (valid.min(), valid.max()) if len(valid) else (0., 1.)
        norm = Normalize(lo, hi if hi > lo else lo + 1)
        cmap = plt.get_cmap('YlOrRd').copy(); cmap.set_bad('white')
        im = ax.imshow(np.ma.masked_invalid(z), aspect='auto', cmap=cmap, norm=norm)
        ax.set(title=title, xticks=range(2), xticklabels=[d[1] for d in DECODERS], yticks=range(len(FAMS)), yticklabels=NAMES)
        ax.axhline(5.5, color='white', lw=3)
        ax.tick_params(axis='x', labelsize=13); ax.tick_params(axis='y', labelsize=14)
        for i, j in np.ndindex(z.shape):
            lab = 'N/A' if (j == 1 and (FAMS[i] == 'plntree' or FAMS[i].startswith('ltn_'))) else '—' if not np.isfinite(z[i, j]) else f'{z[i, j]:.3f}'
            ax.text(j, i, lab, ha='center', va='center', fontsize=13,
                    color='white' if np.isfinite(z[i, j]) and norm(z[i, j]) > .7 else 'black')
        if len(valid) and (not shared or ax is axes[-1]):
            fig.colorbar(im, ax=ax, fraction=.05, pad=.03)
    save(fig, name, pd.DataFrame(rows))
    print(f'{name}: {sum(r["value"] is not None for r in rows)}/{len(rows)} study-cells complete')


if __name__ == '__main__':
    figure([('Prior Bray–Curtis ↓', 'prior', 'bc_energy'),
            ('Prior covariance error ↓\n(0 = real, 1 = zero covariance)', 'prior', 'clr_rel_off')],
           'healthy_single_decoder')
    figure([('Generation (prior) covariance error ↓\n(0 = real, 1 = zero covariance)', 'prior', 'clr_rel_off'),
            ('Reconstruction (posterior) covariance error ↓\n(0 = real, 1 = zero covariance)', 'posterior', 'clr_rel_off')],
           'healthy_single_prior_posterior_cov', shared=True)
