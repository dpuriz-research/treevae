#!/usr/bin/env python
"""Does a KL warmup make DTM's latent space keep information?

Pooled healthy cohort, the study-conditioned neural DTM of the decoder
factorial (learned Gaussian prior, beta=1). Only the KL schedule changes; every
arm ends at beta=1 and uses epochs=3000 (the cosine learning rate runs over the
cap, so the default arm is refit at the same cap). Checkpoint selection starts
once beta reaches 1 (select_after_warmup / beta_cycles in train_treevae.py).

    w20      linear warmup over 20 epochs (the current default)
    w200     linear warmup over 200 epochs
    w1000    linear warmup over 1000 epochs
    sig500   sigmoid warmup over 500 epochs
    cyc4x200 four cycles of 200 epochs (ramp 0->1 over 100, hold 100), then 1

free_bits is not an arm: it is refused with a learned u prior.

    $PY experiments/gen_dtm_warmup.py
Configs: configs/treevae/dtm_warmup/s<seed>__healthy_dtm_<arm>.json (seeds 0-2)
List:    experiments/lists/dtm_warmup_train.txt
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARMS = {'w20': dict(kl_warmup=20, select_after_warmup=True),
        'w200': dict(kl_warmup=200, select_after_warmup=True),
        'w1000': dict(kl_warmup=1000, select_after_warmup=True),
        'sig500': dict(beta_schedule='sigmoid', kl_warmup=500, select_after_warmup=True),
        'cyc4x200': dict(beta_schedule='cyclical', beta_cycle_length=200, beta_cycle_ramp_fraction=0.5,
                         beta_cycles=4)}
CHANGED = {'epochs', 'out_dir', 'kl_warmup', 'select_after_warmup', 'beta_schedule',
           'beta_cycle_length', 'beta_cycle_ramp_fraction', 'beta_cycles'}


def main():
    out = []
    (ROOT / 'configs/treevae/dtm_warmup').mkdir(parents=True, exist_ok=True)
    for seed in range(3):
        base = json.loads((ROOT / f'configs/treevae/full_healthy_factorial/cmd/s{seed}__healthy_dtm_studyon_neural.json').read_text())
        assert base['model'] == 'dm_tree' and float(base['beta']) == 1 and not base['unconditional_sn']
        for arm, extra in ARMS.items():
            cfg = {k: v for k, v in base.items() if not k.startswith('_')}
            cfg.update(extra, epochs=3000, out_dir=f'outputs/dtm_warmup/s{seed}/healthy_dtm_{arm}')
            cfg['_dtm_warmup'] = dict(arm=arm, base=f'full_healthy_factorial s{seed} study-on neural DTM')
            same = lambda d: {k: v for k, v in d.items() if not k.startswith('_') and k not in CHANGED}
            assert same(cfg) == same(base)
            path = ROOT / f'configs/treevae/dtm_warmup/s{seed}__healthy_dtm_{arm}.json'
            path.write_text(json.dumps(cfg, indent=2) + '\n')
            out.append(str(path.relative_to(ROOT)))
    (ROOT / 'experiments/lists').mkdir(exist_ok=True)
    (ROOT / 'experiments/lists/dtm_warmup_train.txt').write_text('\n'.join(out) + '\n')
    print(len(out), 'configs')


if __name__ == '__main__':
    main()
