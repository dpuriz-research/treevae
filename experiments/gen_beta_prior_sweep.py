#!/usr/bin/env python
"""Apply the existing bounded beta design to MoG and Dirichlet LTN latents.

Keep 16 latent coordinates for every family. The learned Dirichlet prior
requires a Dirichlet posterior on the simplex, rather than a Gaussian q.
Include one beta=1 neural DTM reference per prior and seed; no DTM beta grid.
"""
import ast
import csv
import json
from pathlib import Path
import numpy as np
from gen_beta_schedule_sweep import SCHEDULES

ROOT = Path(__file__).resolve().parent.parent
PRIORS = {
    'gaussian': dict(u_prior='learned_gaussian'),
    'mog10': dict(u_prior='learned_mog', u_prior_components=10),
    'dirichlet': dict(u_prior='learned_dirichlet'),
}


def main():
    directory = ROOT / 'configs/treevae/beta_prior_sweep'
    directory.mkdir(parents=True, exist_ok=True)
    syntax = ast.parse((ROOT/'experiments/train_treevae.py').read_text())
    functions = [n for n in syntax.body if isinstance(n, ast.FunctionDef)
                 and n.name in ['beta_at_epoch', 'ladder_end']]
    scope = {'np': np}
    exec(compile(ast.Module(body=functions, type_ignores=[]), 'beta_functions', 'exec'), scope)
    rows, checks = [], []

    def emit(seed, family, prior, schedule, start=1, target=1, speed=100):
        base_path = ROOT/f'configs/treevae/full_healthy_factorial/cmd/s{seed}__healthy_{family}_studyon_neural.json'
        base = json.loads(base_path.read_text())
        cfg = {k: v for k, v in base.items() if not k.startswith('_')}
        cfg.update(PRIORS[prior], epochs=3000, free_bits=0.)
        cfg.pop('u_prior_components', None)
        cfg.update(PRIORS[prior])
        cfg['beta'] = float(target)
        cfg['beta_schedule'] = schedule
        if schedule == 'anneal_down':
            cfg.update(beta_start=float(start), beta_hold_epochs=300,
                       beta_ladder_epochs_per_decade=speed)
            schedule_arm = f'b{start}_to{target}_h300_d{speed}'
        else:
            schedule_arm = 'base' if target == 1 else f'beta{target}_ladder'
            if schedule == 'log_ladder': cfg['beta_ladder_epochs_per_decade'] = 100
        arm = f'{prior}__{family}__{schedule_arm}'
        run = f'outputs/beta_prior_sweep/s{seed}/{arm}'
        reused = False
        if family == 'dtm' and prior == 'gaussian':
            run = base['out_dir']; cfg = base; reused = True
        elif family == 'ltn' and prior == 'mog10' and schedule_arm == 'base':
            candidate = ROOT/f'configs/treevae/richprior/healthy/s{seed}__healthy_ltn_mog10.json'
            if candidate.exists():
                old = json.loads(candidate.read_text())
                ignored = {'out_dir', 'beta_schedule'}
                canonical = lambda d: {k: v for k, v in d.items() if not k.startswith('_') and k not in ignored}
                if canonical(old) == canonical(cfg) and (ROOT/old['out_dir']/'best_model.pt').exists():
                    cfg = old; run = old['out_dir']; reused = True
        cfg['out_dir'] = run
        config = f'configs/treevae/beta_prior_sweep/s{seed}__{arm}.json'
        content = json.dumps(cfg, indent=2) + '\n'
        path = ROOT/config
        if path.exists(): assert path.read_text() == content
        else: path.write_text(content)
        terminal = scope['ladder_end'](cfg) or int(cfg.get('kl_warmup', 20))
        values = np.array([scope['beta_at_epoch'](e, cfg) for e in range(1, cfg['epochs']+1)])
        assert np.allclose(values[terminal-1:], target)
        assert cfg['latent_dim'] == 16 and cfg['holdout'] == base['holdout']
        assert cfg['decoder'] == 'mlp' and cfg['u_prior'] == PRIORS[prior]['u_prior']
        # All data, study conditioning, output residual, and optimizer fields
        # must be identical to the corresponding original decoder config.
        changes = {'u_prior', 'u_prior_components', 'epochs', 'free_bits', 'out_dir',
                   'beta', 'beta_schedule', 'beta_start', 'beta_hold_epochs',
                   'beta_ladder_epochs_per_decade'}
        unchanged = lambda d: {k: v for k, v in d.items() if not k.startswith('_') and k not in changes}
        assert unchanged(cfg) == unchanged(base)
        rows.append(dict(config=config, run_dir=run, arm=arm, schedule_arm=schedule_arm,
                         seed=seed, family=family, prior=prior, start=start, target=target,
                         hold_epochs=300 if schedule == 'anneal_down' else 0,
                         epochs_per_decade=speed if schedule == 'anneal_down' else 0,
                         terminal_epoch=terminal, reused_fit=reused))
        checks.append(dict(arm=arm, seed=seed, terminal_epoch=terminal,
                           latent_dim=16, unchanged_fields=True, reused=reused))

    # Existing Gaussian references score first; they require no new fits.
    for seed in range(5): emit(seed, 'dtm', 'gaussian', 'linear')
    for prior in ['mog10', 'dirichlet']:
        for seed in range(5):
            emit(seed, 'dtm', prior, 'linear')
            emit(seed, 'ltn', prior, 'linear')
            for target in [10, 100, 1000]: emit(seed, 'ltn', prior, 'log_ladder', target=target)
            for start, target, speed in SCHEDULES:
                emit(seed, 'ltn', prior, 'anneal_down', start, target, speed)
    assert len(rows) == 155
    manifest = ROOT/'experiments/beta_prior_sweep_runs.tsv'
    with manifest.open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t', lineterminator='\n')
        writer.writeheader(); writer.writerows(rows)
    output = ROOT/'outputs/beta_prior_sweep/_audit'
    output.mkdir(parents=True, exist_ok=True)
    record = dict(cases=len(rows), reused_fits=sum(r['reused_fit'] for r in rows),
                  new_fits=sum(not r['reused_fit'] for r in rows),
                  ltn_schedules_per_prior=14, seeds=5, dtm_baseline_only=True,
                  dirichlet='learned 16-coordinate prior and Dirichlet posterior; changes latent family',
                  checks=checks)
    (output/'design_validation.json').write_text(json.dumps(record, indent=2)+'\n')
    print({k: v for k, v in record.items() if k != 'checks'})


if __name__ == '__main__': main()
