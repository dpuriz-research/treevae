#!/usr/bin/env python
"""Fit the four missing illustrative checkpoints with one CPU thread per fit."""
import argparse
import copy
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'experiments')]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('arms', nargs='+', choices=['mrvi1', 'mrvi10', 'umog10', 'udirlearn10'])
    a = p.parse_args()
    import torch
    import train_treevae as trainer
    from treevae import bundle_signature
    torch.set_num_threads(1)
    original = trainer.load_bundle
    cache = {}

    def cached_bundle(cfg, root):
        signature = bundle_signature(cfg)
        if signature not in cache:
            cache[signature] = original(cfg, root)
        return copy.deepcopy(cache[signature])

    trainer.load_bundle = cached_bundle
    for arm in a.arms:
        run = ROOT / f'outputs/thesis_latent_20261110/ltn_{arm}'
        if (run / 'best_model.pt').exists():
            print('Already fitted:', arm, flush=True)
            continue
        config = ROOT / f'outputs/thesis_latent_20261110/ltn_{arm}.json'
        sys.argv = ['train_treevae.py', '--config', str(config), '--device', 'cpu']
        print('Refitting:', arm, 'CPU threads:', torch.get_num_threads(), flush=True)
        trainer.main()


if __name__ == '__main__':
    main()
