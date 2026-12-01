#!/usr/bin/env python
"""Paper LTN (Gibbs) vs single-study VAEs on the three largest healthy studies.

Every number is scored on the study's held-out rows with the same code:
  generation      Bray-Curtis energy, |richness error| (taxa), debiased CLR /
                  proportion covariance error (0 = real dependence, 1 = none)
  reconstruction  paired Bray-Curtis, plug-in CLR covariance error
Sources, per held-out seed 0-4:
  Gibbs LTN        outputs/ltn_gibbs_l10/s<seed>/<study>/scores.json  (lambda 10, 2 chains)
  DM / DTM / LTN   outputs/hsingle/s<seed>/<study>/hs_<study>_<cell>/metrics_covd_{prior,posterior}.json
  LTN, annealed    outputs/hsingle_beta/s<seed>/<study>/hs_<study>_ltn_<arm>/... (gen_hsingle_beta.py)

    python experiments/summarize_large_gibbs_vs_vae.py [--csv out.csv]
"""
import argparse, csv, json, statistics as S
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STUDIES = ('LifeLinesDeep_2016', 'AsnicarF_2021', 'ZeeviD_2015')
SHORT = {'LifeLinesDeep_2016': 'LifeLines', 'AsnicarF_2021': 'Asnicar', 'ZeeviD_2015': 'Zeevi'}
METRICS = [('bc', 'prior BC'), ('rich', 'richness err'), ('cov', 'CLR cov'), ('cov_prop', 'prop cov'),
           ('rbc', 'recon BC'), ('rcov', 'recon CLR cov')]


def vae(run):
    try:
        pr = json.loads((run / 'metrics_covd_prior.json').read_text())
        po = json.loads((run / 'metrics_covd_posterior.json').read_text())
    except FileNotFoundError:
        return None
    return dict(bc=pr['bc_energy'], rich=pr['richness_rmse'], cov=pr['clr_rel_off'], cov_prop=pr['prop_rel_off'],
                rbc=po['bc_paired'], rcov=po['clr_rel_off'])


def gibbs(study, seed):
    f = ROOT / f'outputs/ltn_gibbs_l10/s{seed}/{study}/scores.json'
    if not f.exists():
        return None
    g = json.loads(f.read_text())
    return dict(bc=g['gen']['bc_energy'], rich=g['gen']['richness_rmse'], cov=g['gen']['clr_rel_off'],
                cov_prop=g['gen']['prop_rel_off'], rbc=g['recon']['bc_paired'], rcov=g['recon']['clr_rel_off'],
                rhat=g.get('rhat_mu_max'), chains=g.get('chains'))


def collect():
    # Only the planned arms. The beta schedule is chosen on the full healthy cohort
    # (gen_beta_schedule_sweep.py / gen_beta_schedule_r2.py), not on these studies;
    # stray d600/d800 fits under outputs/hsingle_beta were a mistaken tuning run.
    import ast
    tree = ast.parse((ROOT / 'experiments/gen_hsingle_beta.py').read_text())
    node = next(n for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') == 'ARMS')
    arms = list(ast.literal_eval(node.value))
    rows = []
    for seed in range(5):
        for study in STUDIES:
            base = ROOT / f'outputs/hsingle/s{seed}/{study}'
            cells = {'Gibbs LTN (lambda 10)': gibbs(study, seed),
                     'VAE DM': vae(base / f'hs_{study}_dm_mlpdec'),
                     'VAE DTM': vae(base / f'hs_{study}_dtm_mlpdec'),
                     'VAE LTN beta 1 (600 ep)': vae(base / f'hs_{study}_ltn_mlpdec')}
            for arm in arms:
                cells[f'VAE LTN {arm}'] = vae(ROOT / f'outputs/hsingle_beta/s{seed}/{study}/hs_{study}_ltn_{arm}')
            for model, r in cells.items():
                if r:
                    rows.append(dict(model=model, study=study, seed=seed, **r))
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--csv'); a = ap.parse_args()
    rows = collect()
    if a.csv:
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ('model', 'study', 'seed'), k))
        with open(a.csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    models = list(dict.fromkeys(r['model'] for r in rows))
    for key, label in METRICS:
        print(f'\n{label} (mean over seeds; n seeds)')
        print(f"{'model':34s}" + ''.join(f'{SHORT[s]:>16s}' for s in STUDIES) + f"{'mean':>9s}")
        for m in models:
            cells, means = [], []
            for s in STUDIES:
                v = [r[key] for r in rows if r['model'] == m and r['study'] == s and isinstance(r.get(key), (int, float))]
                cells.append(f'{S.mean(v):9.3f} (n={len(v)})' if v else f"{'-':>16s}")
                if v: means.append(S.mean(v))
            print(f'{m:34s}' + ''.join(f'{c:>16s}' for c in cells) + (f'{S.mean(means):9.3f}' if len(means) == 3 else f"{'-':>9s}"))
    rh = [(r['study'], r['seed'], r['rhat']) for r in rows if r['model'].startswith('Gibbs') and r.get('rhat') is not None]
    print('\nGibbs max R-hat (mu):', ', '.join(f'{SHORT[s]} s{d}: {x:.2f}' for s, d, x in rh) or 'none yet')


if __name__ == '__main__':
    main()
