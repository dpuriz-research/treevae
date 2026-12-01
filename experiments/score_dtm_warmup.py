#!/usr/bin/env python
"""Score the DTM warmup arms (gen_dtm_warmup.py) plus the 600-epoch reference.

Per run, on the pooled healthy cohort:
  latent information  KL(u) at the selected epoch (validation, nats/sample),
                      active dimensions (variance of the posterior mean > 0.01),
                      study readout from u (5-fold balanced accuracy / chance)
  generation          prior Bray-Curtis energy, richness error, plug-in F_p
  reconstruction      paired Bray-Curtis (10 draws per held-out row)
Generation and reconstruction use cov_debiased.py's protocol and seeds.

    python experiments/score_dtm_warmup.py --task i --tasks n
Writes outputs/dtm_warmup/_scores/<arm>_s<seed>.json
"""
import argparse, csv, json, logging, sys
from collections import OrderedDict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'experiments')]
OUT = ROOT / 'outputs/dtm_warmup/_scores'


def runs():
    out = []
    for seed in range(3):
        out.append(('factorial_600', seed, f'outputs/full_healthy_factorial/s{seed}/healthy_dtm_studyon_neural'))
        for arm in ['w20', 'w200', 'w1000', 'sig500', 'cyc4x200']:
            out.append((arm, seed, f'outputs/dtm_warmup/s{seed}/healthy_dtm_{arm}'))
    return out


def latent(m, b, test):
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict
    from sklearn.metrics import balanced_accuracy_score
    idx = np.flatnonzero(~test)
    counts, st = b['dataset'].counts[idx], b['dataset'].b_n[idx]
    mus = []
    with torch.no_grad():
        for i in range(0, len(idx), 1024):
            mus.append(m.encode(counts[i:i + 1024], st[i:i + 1024])[0].numpy())
    mu = np.concatenate(mus); y = st.numpy()
    active = int((mu.var(0) > 0.01).sum())
    pred = cross_val_predict(LogisticRegression(max_iter=2000), (mu - mu.mean(0)) / (mu.std(0) + 1e-8), y, cv=5)
    return dict(active_dims=active, latent_dim=int(mu.shape[1]),
                study_readout_x_chance=float(balanced_accuracy_score(y, pred) * len(np.unique(y))))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--task', type=int, default=0); ap.add_argument('--tasks', type=int, default=1)
    a = ap.parse_args()
    import torch
    import evaluate_cov_frobenius as C
    import cov_debiased as CD
    torch.set_num_threads(2); logging.basicConfig(level=logging.INFO)
    log = logging.getLogger('dtm_warmup'); OUT.mkdir(parents=True, exist_ok=True); cache = OrderedDict(); failed = 0
    for arm, seed, rd in runs()[a.task::a.tasks]:
        run = ROOT / rd; dest = OUT / f'{arm}_s{seed}.json'
        if dest.exists() or not (run / 'best_model.pt').exists():
            continue
        try:
            hist = list(csv.DictReader((run / 'training_history.csv').open()))
            best = min(hist, key=lambda h: float(h['val_loss']))
            res = dict(arm=arm, seed=seed, run_dir=rd, epochs=len(hist), best_epoch=int(best['epoch']),
                       kl_u=float(best['val_kl']))
            args = argparse.Namespace(tail_temp=1., tail_cutoff=1e-3, min_batch_n=15, require_holdout=True)
            m, b, batches, _, cfg, test = C.load_run(run, cache, args, log)
            res.update(latent(m, b, test))
            prior, _ = CD.score(run, 'prior', 1., 1e-3, 'stochastic', 'dtm', cache, log)
            post, _ = CD.score(run, 'posterior', 1., 1e-3, 'stochastic', 'dtm', cache, log)
            num = den = 0.
            for bid, real, gen in C.prior_draws(m, b, batches, 500, test):
                t = C.cov_terms(real, gen, True); num += t['offdiag']; den += t['real_offdiag_norm']
            res.update(prior_bc=prior['bc_energy'], richness=prior['richness_rmse'], F_p=num / den,
                       recon_bc=post['bc_paired'])
            dest.write_text(json.dumps(res, indent=1) + '\n'); log.info(f'ok {arm} s{seed}')
        except Exception as e:
            failed += 1; log.exception(f'FAILED {rd}: {e}')
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
