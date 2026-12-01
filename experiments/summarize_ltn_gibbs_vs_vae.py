#!/usr/bin/env python
"""Paper LTN (PG Gibbs) vs the per-study VAE fits, healthy-cohort single studies.

Reads outputs/ltn_gibbs_l10/s0/<study>/scores.json (two chains, lambda=10, logn start,
10k iterations), outputs/dtm_bayes_single/s0/<study>/scores.json (single-population
Bayesian DTM) and the VAE scores carried in the Gibbs score files (hsingle seed 0, the
same held-out split). Generation only, scored on the held-out rows:
  dep   debiased CLR off-diagonal covariance error (0 = real dependence, 1 = none)
  BC    Bray-Curtis energy distance
  dR    |mean richness generated - real| (taxa)

    python experiments/summarize_ltn_gibbs_vs_vae.py [--csv out.csv]
"""
import argparse, csv, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--csv'); a = ap.parse_args()
    rows = []
    for f in sorted((ROOT / 'outputs/ltn_gibbs_l10/s0').glob('*/scores.json')):
        g = json.loads(f.read_text()); s = g['study']; v = g['vae']
        d = ROOT / f'outputs/dtm_bayes_single/s0/{s}/scores.json'
        d = json.loads(d.read_text())['gen'] if d.exists() else {}
        r = dict(study=s, n_train=g['n_train'], gibbs_rhat_mu=g.get('rhat_mu_max'),
                 gibbs_rhat_share=g.get('rhat_mu_share_over_1_1'),
                 gibbs_dep=g['gen']['clr_rel_off'], gibbs_bc=g['gen']['bc_energy'], gibbs_dR=abs(g['gen']['extra_taxa']),
                 dtmbayes_dep=d.get('clr_rel_off'), dtmbayes_bc=d.get('bc_energy'),
                 dtmbayes_dR=abs(d['extra_taxa']) if 'extra_taxa' in d else None)
        for c in ('ltn_mlpdec', 'ltn_nodec', 'dtm_mlpdec', 'dm_mlpdec'):
            if c in v:
                r[f'vae_{c}_dep'] = v[c]['gen_clr_rel_off']; r[f'vae_{c}_bc'] = v[c]['gen_bc_energy']
                r[f'vae_{c}_dR'] = v[c]['gen_richness_rmse']
        rows.append(r)
    rows.sort(key=lambda r: -r['n_train'])
    f = lambda x, p=2: '   -' if x is None else f'{x:.{p}f}'
    print(f"{'study':20s}{'n':>5s} | {'Gibbs LTN':^27s} | {'VAE LTN (MLP dec)':^20s} | {'VAE LTN (no dec)':^20s} | {'Bayes DTM':^13s} | {'VAE DTM':^13s} | {'VAE DM':^6s}")
    print(f"{'':25s} | {'Rhat':>5s} {'dep':>5s} {'BC':>6s} {'dR':>5s}   | {'dep':>5s} {'BC':>6s} {'dR':>5s}  | {'dep':>5s} {'BC':>6s} {'dR':>5s}  | {'dep':>5s} {'BC':>6s} | {'dep':>5s} {'BC':>6s} | {'dep':>5s}")
    for r in rows:
        g = lambda k, p=2: f(r.get(k), p)
        print(f"{r['study']:20s}{r['n_train']:5d} | {g('gibbs_rhat_mu'):>5s} {g('gibbs_dep'):>5s} {g('gibbs_bc',3):>6s} {g('gibbs_dR',0):>5s}   | "
              f"{g('vae_ltn_mlpdec_dep'):>5s} {g('vae_ltn_mlpdec_bc',3):>6s} {g('vae_ltn_mlpdec_dR',0):>5s}  | "
              f"{g('vae_ltn_nodec_dep'):>5s} {g('vae_ltn_nodec_bc',3):>6s} {g('vae_ltn_nodec_dR',0):>5s}  | "
              f"{g('dtmbayes_dep'):>5s} {g('dtmbayes_bc',3):>6s} | {g('vae_dtm_mlpdec_dep'):>5s} {g('vae_dtm_mlpdec_bc',3):>6s} | {g('vae_dm_mlpdec_dep'):>5s}")
    if a.csv:
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k != 'study', k != 'n_train', k))
        with open(a.csv, 'w', newline='') as fh:
            w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(rows)


if __name__ == '__main__':
    main()
