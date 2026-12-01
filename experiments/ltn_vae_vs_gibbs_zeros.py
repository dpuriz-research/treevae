#!/usr/bin/env python
"""Why does the LTN VAE make no zeros when the Gibbs LTN does? A decomposition.

At every ONE-SIDED split in the training rows (y(A) > 0 reads, all on one side),
how many reads does each fit expect on the empty side, Y * sigmoid(+-psi)? A fit that
treats the taxon as absent expects ~0; the VAE's generations suggest it expects ~1-2.
Four posteriors over psi for the same rows:
  E1 vae_amortized     the VAE's own q (encoder posterior means of u and eps)
  E2 vae_rowwise_vi    a Gaussian q(psi) = N(a, diag v) optimised PER ROW against the VAE's
                       learned marginal prior N(m, C) (no encoder): the amortisation gap
  E3 vae_prior_exact   the exact posterior under the same VAE prior N(m, C), by PG Gibbs:
                       the Gaussian-q approximation gap
  E4 gibbs_paper       the paper's LTN: exact posterior under its OWN learned (mu, Omega)
E1 ~ E2 ~ E3 >> E4 means the cause is the learned prior (variational EM settles on a
narrow Sigma), not the encoder or the shape of q. Also reported: each prior's node sd
at those nodes and how often it generates a split beyond 1/depth.

    python experiments/ltn_vae_vs_gibbs_zeros.py --study ZeeviD_2015
"""
import argparse, json, logging, sys
from collections import OrderedDict
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'experiments')]
from treevae import ltn_gibbs as G  # noqa: E402

CAP, SWEEPS, DRAWS = 300, 150, 10


def empty_side_reads(psi, Y, YL, mask):
    """E[reads on the empty side] at one-sided entries; psi (S, n, p) samples or (n, p)."""
    psi = np.asarray(psi)
    if psi.ndim == 2:
        psi = psi[None]
    lam = np.where(YL == 0, Y * (1 / (1 + np.exp(-psi))), Y * (1 / (1 + np.exp(psi))))   # (S, n, p)
    lam = lam.mean(0)[mask]
    return dict(median=float(np.median(lam)), mean=float(lam.mean()),
                share_below_0p05=float((lam < .05).mean()), share_above_1=float((lam > 1).mean()))


def exact_posterior(Y, YL, mu, Om, rng, chains=DRAWS):
    """psi | data under N(mu, Om^-1): PG Gibbs on psi only, several chains."""
    kap = YL - Y / 2; out = []
    for _ in range(chains):
        psi = G.init_psi_logn(Y, YL)
        for _ in range(SWEEPS):
            psi = G.draw_psi(kap, G.draw_pg(Y, psi, rng), Om, mu, rng)
        out.append(psi)
    return np.stack(out)


def rowwise_vi(Y, YL, m, C, a0, steps=3000, mc=8, seed=0):
    torch.manual_seed(seed)
    Yt, YLt = torch.tensor(Y), torch.tensor(YL)
    Ci = torch.tensor(np.linalg.inv(C)); m_t = torch.tensor(m); logdetC = float(np.linalg.slogdet(C)[1])
    a = torch.tensor(a0, requires_grad=True); lv = torch.full_like(a, -2.0, requires_grad=True)
    opt = torch.optim.Adam([a, lv], lr=0.05)
    p = Y.shape[1]
    for t in range(steps):
        eps = torch.randn((mc,) + a.shape, dtype=a.dtype)
        psi = a + torch.exp(lv / 2) * eps
        ll = (YLt * torch.nn.functional.logsigmoid(psi) + (Yt - YLt) * torch.nn.functional.logsigmoid(-psi)).sum(-1).mean(0)
        d = a - m_t
        kl = 0.5 * ((torch.exp(lv) * torch.diagonal(Ci)).sum(-1) + ((d @ Ci) * d).sum(-1) - p + logdetC - lv.sum(-1))
        loss = (kl - ll).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        eps = torch.randn((64,) + a.shape, dtype=a.dtype)
        return (a + torch.exp(lv / 2) * eps).numpy(), a.detach().numpy()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--study', default='ZeeviD_2015')
    ap.add_argument('--cells', nargs='+', default=['hsingle:ltn_nodec', 'hsingle:ltn_mlpdec', 'fullcov:ltn_nodec_full'])
    a = ap.parse_args()
    import evaluate_cov_frobenius as ecf
    torch.set_num_threads(4)
    args = argparse.Namespace(tail_temp=1.0, tail_cutoff=1e-3, min_batch_n=15, require_holdout=True)
    st = a.study; cache = OrderedDict(); rng = np.random.default_rng(5); res = {}
    for spec in a.cells:
        root, cell = spec.split(':')
        run = ROOT / (f'outputs/hsingle/s0/{st}/hs_{st}_{cell}' if root == 'hsingle'
                      else f'outputs/ltn_vae_fullcov/s0/{st}/hs_{st}_{cell}')
        model, bundle, _, _, _, test = ecf.load_run(run, cache, args, logging.getLogger('x'))
        test = np.asarray(test, bool)
        L = bundle['left_mask'].numpy().astype(float); P_ = bundle['parent_mask'].numpy().astype(float)
        C = bundle['dataset'].counts.numpy().astype(float)
        rows = np.flatnonzero(~test)
        rows = np.sort(np.random.default_rng(0).choice(rows, min(CAP, len(rows)), replace=False))
        Y, YL = G.node_counts(C[rows], L, P_)
        one = (Y > 0) & ((YL == 0) | (YL == Y))
        if 'gibbs' not in res:     # the paper's LTN under its own fitted (mu, Omega)
            ch = np.load(ROOT / f'outputs/ltn_gibbs_lam/10/s0/{st}/chain0.npz')
            draws = []
            for j in rng.choice(len(ch['mu']), DRAWS, replace=False):
                draws.append(exact_posterior(Y, YL, ch['mu'][j].astype(float), ch['Omega'][j].astype(float), rng, chains=1)[0])
            gen = np.concatenate([rng.multivariate_normal(ch['mu'][j].astype(float), np.linalg.inv(ch['Omega'][j].astype(float)), 200)
                                  for j in rng.choice(len(ch['mu']), 50, replace=False)])
            frac_os = one.sum(0) / np.maximum((Y > 0).sum(0), 1); nodes = frac_os >= .2
            res['gibbs'] = dict(E4_exact_posterior_own_prior=empty_side_reads(np.stack(draws), Y, YL, one),
                                prior_node_sd=float(np.median(gen.std(0)[nodes])),
                                prior_beyond_detection=float(np.median((np.abs(gen[:, nodes]) > np.log(1e5)).mean(0))),
                                real_one_sided=float(np.median(frac_os[nodes])))
        with torch.no_grad():
            P = model.reconstruct(torch.tensor(C[rows], dtype=torch.float32), torch.zeros(len(rows), dtype=torch.long)).double().numpy()
            gen_P = model.generate(0, 20000).double().numpy()
        clip = lambda X: np.clip(X, 1e-300, None)
        psi_amort = np.log(clip(P) @ L.T) - np.log(clip(P) @ (P_ - L).T)
        gpsi = np.log(clip(gen_P) @ L.T) - np.log(clip(gen_P) @ (P_ - L).T)
        m, Cv = gpsi.mean(0), np.cov(gpsi, rowvar=False) + 1e-6 * np.eye(gpsi.shape[1])
        vi_samples, _ = rowwise_vi(Y, YL, m, Cv, psi_amort)
        exact = exact_posterior(Y, YL, m, np.linalg.inv(Cv), rng)
        res[spec] = dict(E1_amortized=empty_side_reads(psi_amort, Y, YL, one),
                         E2_rowwise_gaussian_vi=empty_side_reads(vi_samples, Y, YL, one),
                         E3_exact_posterior_vae_prior=empty_side_reads(exact, Y, YL, one),
                         prior_node_sd=float(np.median(gpsi.std(0)[nodes])),
                         prior_beyond_detection=float(np.median((np.abs(gpsi[:, nodes]) > np.log(1e5)).mean(0))))
        print(spec, json.dumps(res[spec]), flush=True)
    print('gibbs', json.dumps(res['gibbs']), flush=True)
    out = ROOT / 'outputs/ltn_vae_vs_gibbs_zeros'; out.mkdir(parents=True, exist_ok=True)
    (out / f'{st}.json').write_text(json.dumps(res, indent=1) + '\n')


if __name__ == '__main__':
    main()
