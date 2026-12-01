#!/usr/bin/env python
"""Annealed-beta LTN VAE on the three largest healthy studies, each fit alone.

For the comparison with the paper's LTN (Polya-Gamma Gibbs, run_ltn_gibbs_single.py)
and the single-study DM/DTM VAEs. Base config: the study's own single-study LTN
(configs/treevae/hsingle, neural decoder, learned Gaussian prior, rank-8 psi
covariance, 100,000 reads, its 70/30 held-out split). Only the beta schedule and
the epoch cap change.

Arms: the leading pooled-cohort schedules (gen_beta_schedule_sweep.py,
gen_beta_schedule_r2.py) plus a beta=1 control. Every arm uses epochs=3000:
annealing needs up to 1500 epochs to reach its final beta, and the cosine
learning-rate schedule runs over cfg["epochs"], so the control is refit at the
same cap rather than compared with the original 600-epoch fits.

    $PY experiments/gen_hsingle_beta.py [--check]
Configs:  configs/treevae/hsingle_beta/s<seed>__hs_<study>_ltn_<arm>.json
Runs:     outputs/hsingle_beta/s<seed>/<study>/hs_<study>_ltn_<arm>
Lists:    experiments/lists/hsingle_beta_train.txt (one config per line)
Scoring:  experiments/covd_hsingle_beta_runs.tsv (cov_debiased.py, tags prior/posterior,
          the same files the Gibbs score's VAE entries read)
"""
import argparse, ast, csv, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
STUDIES = ('LifeLinesDeep_2016', 'AsnicarF_2021', 'ZeeviD_2015')
# name -> (start, end, hold, epochs per decade); None = constant beta 1 control
ARMS = {'b1_e3000': None,
        'b1000_to1_h300_d100': (1000, 1, 300, 100),
        'b1000_to1_h300_d200': (1000, 1, 300, 200),
        'b10000_to1_h300_d200': (10000, 1, 300, 200),
        'b1000_to1_h300_d400': (1000, 1, 300, 400),
        'b1000_to3_h300_d200': (1000, 3, 300, 200),
        'b1000_to10_h300_d200': (1000, 10, 300, 200),
        'b1000_to100_h300_d100': (1000, 100, 300, 100)}
CHANGED = {'beta', 'beta_schedule', 'beta_start', 'beta_hold_epochs',
           'beta_ladder_epochs_per_decade', 'epochs', 'out_dir'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    tree = ast.parse((ROOT/'experiments/train_treevae.py').read_text())
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ['beta_at_epoch', 'ladder_end']]
    env = {'np': np}
    exec(compile(ast.Module(body=funcs, type_ignores=[]), 'train_treevae_beta', 'exec'), env)
    cfg_dir = ROOT/'configs/treevae/hsingle_beta'
    configs, covd = [], []
    for seed in range(5):
        for study in STUDIES:
            base = json.loads((ROOT/f'configs/treevae/hsingle/cmd/s{seed}__hs_{study}_ltn_mlpdec.json').read_text())
            assert base['model'] == 'tree' and base['unconditional_sn'] and base['count_depth'] == 100000
            assert base['decoder'] == 'mlp' and base['holdout']['seed'] == seed
            for arm, sched in ARMS.items():
                run = f'outputs/hsingle_beta/s{seed}/{study}/hs_{study}_ltn_{arm}'
                cfg = {k: v for k, v in base.items() if not k.startswith('_')}
                cfg.update(epochs=3000, out_dir=run)
                if sched is None:
                    cfg['beta'] = 1.0
                else:
                    start, end, hold, speed = sched
                    cfg.update(beta=float(end), beta_schedule='anneal_down', beta_start=float(start),
                               beta_hold_epochs=hold, beta_ladder_epochs_per_decade=speed)
                cfg['_hsingle_beta'] = dict(study=study, arm=arm, base=f'hsingle s{seed} ltn_mlpdec')
                same = lambda d: {k: v for k, v in d.items() if not k.startswith('_') and k not in CHANGED}
                assert same(cfg) == same(base), (study, arm)
                if sched is not None:
                    finish = env['ladder_end'](cfg)
                    beta = np.array([env['beta_at_epoch'](e, cfg) for e in range(1, cfg['epochs'] + 1)])
                    assert np.allclose(beta[finish - 1:], sched[1]) and finish + cfg['patience'] < cfg['epochs']
                path = f'configs/treevae/hsingle_beta/s{seed}__hs_{study}_ltn_{arm}.json'
                if not a.check:
                    cfg_dir.mkdir(parents=True, exist_ok=True)
                    dest, content = ROOT/path, json.dumps(cfg, indent=2) + '\n'
                    if dest.exists():
                        assert dest.read_text() == content, path
                    else:
                        dest.write_text(content)
                configs.append(path)
                for mode in ('prior', 'posterior'):
                    covd.append(dict(section='hsingle_beta', group=study, run_dir=run, mode=mode, tail_temp='1.0',
                                     tail_cutoff='0.001', sampling='stochastic', family='', tag=mode))
    print(f'{len(configs)} configs ({len(ARMS)} arms x {len(STUDIES)} studies x 5 seeds), {len(covd)} scoring rows')
    if not a.check:
        (ROOT/'experiments/lists').mkdir(exist_ok=True)
        (ROOT/'experiments/lists/hsingle_beta_train.txt').write_text('\n'.join(configs) + '\n')
        with (ROOT/'experiments/covd_hsingle_beta_runs.tsv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(covd[0]), delimiter='\t')
            w.writeheader(); w.writerows(covd)


if __name__ == '__main__':
    main()
