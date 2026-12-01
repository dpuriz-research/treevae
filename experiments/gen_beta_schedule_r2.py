#!/usr/bin/env python
"""Second anneal-down round: pooled healthy study-conditioned LTN only.

Round 1 (gen_beta_schedule_sweep.py) found that starting above 1000 adds
nothing, slower decay helps, and the final beta sets the trade-off between
prior generation and reconstruction. This round varies one setting at a time
around start=1000, hold=300, 200 epochs per decade:

    end value   1, 2, 3, 5, 10, 20, 50
    decay       200, 400, 600 epochs per decade (end 1)
    hold        0, 300, 1000 epochs (end 1)
    start       300 vs 1000 (end 1)

Round 3 (--round 3) follows round 2's first seeds: prior generation kept
improving with slower decay (200 -> 600 epochs per decade) and a longer hold
(300 -> 1000 epochs), while reconstruction slowly worsened, and end values of
2-5 were no better than 1. It extends the time spent at high beta, end 1:

    hold 300, 800 epochs per decade      hold 600, 400 / 600 per decade
    hold 1000, 400 per decade            hold 1500, 200 per decade

Round 4 (--round 4): reconstruction may give a little, so end beta 10, 20
or 50 with hold 300 + 600 per decade, or hold 1000 + 400 per decade.

Everything else is round 1's config, including epochs=3000: the cosine
learning-rate schedule runs over cfg["epochs"], so changing the cap would
change the learning rate too. Every arm reaches its final beta by epoch 2700.
Same five split/training seeds.

    $PY experiments/gen_beta_schedule_r2.py [--round 2|3|4] [--check]
Configs: configs/treevae/beta_schedules_r<round>/s<seed>__healthy_ltn_<arm>.json
Runs:    outputs/beta_schedules_r<round>/s<seed>/healthy_ltn_<arm>
Manifest: experiments/beta_schedule_r<round>_runs.tsv (read by run_beta_schedule_sweep.py)
"""
import argparse, ast, csv, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
# (start, end, hold epochs, epochs per decade)
SCHEDULES = [(1000, 1, 300, 200),
             (1000, 1, 300, 400), (1000, 1, 300, 600),
             (1000, 1, 0, 200), (1000, 1, 1000, 200),
             (1000, 2, 300, 200), (1000, 3, 300, 200), (1000, 5, 300, 200),
             (1000, 10, 300, 200), (1000, 20, 300, 200), (1000, 50, 300, 200),
             (300, 1, 300, 200)]
ROUNDS = {2: SCHEDULES,
          3: [(1000, 1, 300, 800), (1000, 1, 600, 400), (1000, 1, 600, 600),
              (1000, 1, 1000, 400), (1000, 1, 1500, 200)],
          # Round 4: some reconstruction loss is acceptable, so end above 1
          # (round 2: end 20-50 gave the best prior BC) combined with the slower
          # decay / longer hold that also helped.
          4: [(1000, 10, 300, 600), (1000, 20, 300, 600), (1000, 50, 300, 600),
              (1000, 10, 1000, 400), (1000, 20, 1000, 400), (1000, 50, 1000, 400)]}
SCHEDULE_KEYS = {'beta', 'beta_schedule', 'beta_start', 'beta_hold_epochs',
                 'beta_ladder_epochs_per_decade', 'epochs', 'out_dir'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true', help='validate only, write nothing')
    ap.add_argument('--round', type=int, default=2, choices=sorted(ROUNDS))
    a = ap.parse_args()
    tree = ast.parse((ROOT/'experiments/train_treevae.py').read_text())
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ['beta_at_epoch', 'ladder_end']]
    env = {'np': np}
    exec(compile(ast.Module(body=funcs, type_ignores=[]), 'train_treevae_beta', 'exec'), env)
    r = a.round
    cfg_dir = ROOT/f'configs/treevae/beta_schedules_r{r}'
    if not a.check:
        cfg_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in range(5):
        base = json.loads((ROOT/f'configs/treevae/full_healthy_factorial/cmd/s{seed}__healthy_ltn_studyon_neural.json').read_text())
        assert base['model'] == 'tree' and not base['unconditional_sn'] and base['count_depth'] == 100000
        for start, end, hold, speed in ROUNDS[r]:
            arm = f'b{start}_to{end}_h{hold}_d{speed}'
            run = f'outputs/beta_schedules_r{r}/s{seed}/healthy_ltn_{arm}'
            config = f'configs/treevae/beta_schedules_r{r}/s{seed}__healthy_ltn_{arm}.json'
            cfg = dict(base, beta=float(end), beta_schedule='anneal_down', beta_start=float(start),
                       beta_hold_epochs=hold, beta_ladder_epochs_per_decade=speed, epochs=3000, out_dir=run)
            for k in ['_healthy_factorial', '_beta', '_comment']:
                cfg.pop(k, None)
            cfg[f'_beta_schedule_r{r}'] = dict(arm=arm, base=f'full_healthy_factorial s{seed} study-on neural LTN',
                                            start=start, target=end, hold_epochs=hold, epochs_per_decade=speed)
            same = lambda d: {k: v for k, v in d.items() if not k.startswith('_') and k not in SCHEDULE_KEYS}
            assert same(cfg) == same(base), arm
            finish = env['ladder_end'](cfg)
            beta = np.array([env['beta_at_epoch'](e, cfg) for e in range(1, cfg['epochs'] + 1)])
            assert np.all(beta[:hold] == start) and np.all(np.diff(beta) <= 0)
            assert np.allclose(beta[finish - 1:], end, rtol=0, atol=1e-12) and beta[finish - 2] > end
            assert finish + cfg['patience'] < cfg['epochs'], (arm, finish)
            if not a.check:
                dest = ROOT/config
                content = json.dumps(cfg, indent=2) + '\n'
                if dest.exists():
                    assert dest.read_text() == content, config
                else:
                    dest.write_text(content)
            rows.append(dict(config=config, run_dir=run, arm=arm, seed=seed, start=start, target=end,
                             hold_epochs=hold, epochs_per_decade=speed, terminal_epoch=finish,
                             reused_fit=False))
    print(f'round {r}: {len(rows)} runs: {len(ROUNDS[r])} schedules x 5 seeds; '
          f'beta reaches its target by epoch {min(r["terminal_epoch"] for r in rows)}-'
          f'{max(r["terminal_epoch"] for r in rows)} of 3000')
    if not a.check:
        with (ROOT/f'experiments/beta_schedule_r{r}_runs.tsv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t')
            w.writeheader(); w.writerows(rows)


if __name__ == '__main__':
    main()
