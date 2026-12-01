#!/usr/bin/env python
"""Where does LTN put the study effect, and what does that do to generation?

LTN writes a sample's tree log-odds as phi = mu(z) + eta. The study can reach
phi through z (shared latent plus study map) or, because eta's encoder also
sees the study, through eta. Training rows only, healthy cohort:

1. Study effect by component: per node, the share of the variance of mu(z) and
   of the encoded eta (posterior means) that lies BETWEEN studies, their
   totals, and how many directions the between-study means of eta span.
2. Study readout: balanced accuracy of a logistic regression predicting the
   study from u, z and eta (5-fold CV), as a multiple of chance.
3. Generation arms (u from the prior, study map as fitted, only eta varies),
   scored against each study's held-out rows:
     prior        N(0, Sigma) as fitted
     total        N(m, S_total)       moments of all encodings (close to prior)
     within       N(m, S_within)      pooled within-study covariance, no study means
     study_mean   N(m_b, S_within)    study means + pooled within-study covariance
     study_gauss  N(m_b, S_b)         the study's own mean and covariance
     pooled_emp   eta drawn from the encodings of all studies (exact, non-Gaussian)
     study_emp    eta drawn from the target study's own encodings
     recon        posterior-predictive reconstructions of the held-out rows
                  themselves (u and eta from q), as a reference
     study_joint  u AND eta drawn together from q of the same training rows of
                  the target study (the best any prior could do with this
                  decoder; two-sample against the held-out rows)
     study_joint_gauss  a two-stage model: a Gaussian (Ledoit-Wolf shrinkage)
                  fitted after training to the study's q-draws of (u, eta),
                  sampled jointly
   Each arm: debiased CLR off-diagonal covariance error (0 = real, 1 = no
   covariance), Bray-Curtis energy, richness, the mean CLR correlation of
   sibling taxa, and presence/absence covariance alignment.

    python experiments/diag_ltn_eta_study.py --run <ltn run> --out <prefix>
"""
import argparse, logging, sys
from collections import OrderedDict
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'experiments')]
import evaluate_cov_frobenius as cov
import cov_debiased as cd
from evaluate_paper_metrics import bray_curtis, energy_distance
from treevae.eval_metrics import clr
from treevae.tree import sample_counts

ap = argparse.ArgumentParser(); ap.add_argument('--run', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--modes', default='prior,total,within,study_mean,study_gauss')
ap.add_argument('--gen-only', action='store_true', help='skip parts 1-2 (reuse their csvs)')
ap.add_argument('--readout-per-study', type=int, default=200, help='training rows per study for the readout fits')
a = ap.parse_args(); torch.set_num_threads(4)
args = argparse.Namespace(tail_temp=1., tail_cutoff=.001, min_batch_n=15, require_holdout=True)
m, bundle, batches, _, cfg, test = cov.load_run(ROOT / a.run, OrderedDict(), args, logging.getLogger('e'))
res = m.psi_residual
C = bundle['dataset'].counts; st = bundle['dataset'].b_n; s = st.numpy()
P = (C / C.sum(-1, keepdim=True)).numpy(); K = P.shape[1]; N = 500
train = np.flatnonzero(~test); s_tr = s[train]
studies = np.unique(s_tr)

with torch.no_grad():
    U, ULV, Z, MU, EM, EL = [], [], [], [], [], []
    for i in np.array_split(train, 20):
        h = m._enc_hidden(C[i], st[i]); u = m._posterior_mean(h)
        z = m._apply_uz(u, st[i], h=h, posterior=True)
        em_, el_ = res.posterior(h)
        U.append(u); ULV.append(m.encode(C[i], st[i])[1]); Z.append(z); MU.append(m.decode(z, st[i])[0])
        EM.append(em_); EL.append(el_)
U, ULV, Z, MU, EM, EL = (torch.cat(t).numpy().astype(np.float64) for t in (U, ULV, Z, MU, EM, EL))
rng = np.random.default_rng(0)
SAMP = EM + np.exp(EL / 2) * rng.standard_normal(EM.shape)       # draws from q(eta | x)


# ── 1. between-study share of variance, by component and node ────────────────
if not a.gen_only:
    def between(X):
        mean = X.mean(0)
        ss_tot = ((X - mean) ** 2).sum(0)
        ss_b = sum((s_tr == b).sum() * (X[s_tr == b].mean(0) - mean) ** 2 for b in studies)
        return ss_b, ss_tot


    clade = (bundle['parent_mask'].numpy() > 0).sum(1)                # leaves under each node
    node = pd.DataFrame(dict(node=np.arange(EM.shape[1]), clade_size=clade))
    summary = dict(run=a.run, n_train=len(train), n_studies=len(studies))
    for lab, X in (('mu', MU), ('eta', EM), ('phi', MU + EM)):
        b_, t_ = between(X)
        node[f'{lab}_between_share'] = b_ / np.maximum(t_, 1e-12)
        node[f'{lab}_sd'] = np.sqrt(t_ / len(X))
        summary[f'{lab}_between_ss'] = float(b_.sum()); summary[f'{lab}_total_ss'] = float(t_.sum())
        summary[f'{lab}_between_share'] = float(b_.sum() / t_.sum())
    node.to_csv(a.out + '_nodes.csv', index=False)

    Mb = np.stack([np.sqrt((s_tr == b).sum()) * (EM[s_tr == b].mean(0) - EM.mean(0)) for b in studies])
    ev = np.clip(np.linalg.eigvalsh(Mb.T @ Mb)[::-1], 0, None)
    summary['eta_study_means_eff_rank'] = float(ev.sum() ** 2 / (ev ** 2).sum())
    summary['eta_study_means_n90'] = int(np.searchsorted(np.cumsum(ev) / ev.sum(), 0.9) + 1)
    summary['latent_dim'] = U.shape[1]


    # ── 2. study readout ─────────────────────────────────────────────────────────
    sub = np.concatenate([np.random.default_rng(1).permutation(np.flatnonzero(s_tr == b))[:a.readout_per_study]
                          for b in studies])                            # capped per study (HMC has ~300)

    def readout(X):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0))
        pred = cross_val_predict(clf, X[sub], s_tr[sub], cv=StratifiedKFold(5, shuffle=True, random_state=0))
        return balanced_accuracy_score(s_tr[sub], pred) * len(studies)   # x chance


    for lab, X in (('u', U), ('z', Z), ('eta', EM)):
        summary[f'readout_{lab}_x_chance'] = float(readout(X))
    pd.DataFrame([summary]).to_csv(a.out + '_summary.csv', index=False)
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in summary.items()}, flush=True)

# ── 3. generation arms ───────────────────────────────────────────────────────
mean_all = SAMP.mean(0)
S_total = np.cov(SAMP, rowvar=False)
cent = np.concatenate([SAMP[s_tr == b] - SAMP[s_tr == b].mean(0) for b in studies])
S_within = cent.T @ cent / (len(SAMP) - len(studies))
I = 1e-6 * np.eye(len(mean_all))
L_total, L_within = np.linalg.cholesky(S_total + I), np.linalg.cholesky(S_within + I)

PM = bundle['parent_mask'].numpy() > 0
lca = np.full((K, K), K, dtype=int)
for leaves in sorted((np.flatnonzero(r) for r in PM), key=len, reverse=True):
    lca[np.ix_(leaves, leaves)] = len(leaves)
iu = np.triu_indices(K, 1); sib = lca[iu] == 2


def sib_corr(X):
    c = np.nan_to_num(np.corrcoef(clr(X, eps=1e-6), rowvar=False))
    return float(c[iu][sib].mean())


def pa_align(R, G):
    a_, b_ = np.cov((R > 0).astype(float), rowvar=False)[iu], np.cov((G > 0).astype(float), rowvar=False)[iu]
    return float(a_ @ b_ / max(np.linalg.norm(a_) * np.linalg.norm(b_), 1e-15))


@torch.no_grad()
def gen(b, mode):
    torch.manual_seed(5000 + b); g = np.random.default_rng(7000 + b); sb = torch.full((N,), b, dtype=torch.long)
    z = m._apply_uz(m.sample_u_prior(N, 'cpu'), sb, sample=True)
    white = g.standard_normal((N, len(mean_all)))
    if mode == 'prior':
        eps = res.sample_prior(N, 'cpu').numpy()
    elif mode == 'total':
        eps = mean_all + white @ L_total.T
    elif mode == 'within':
        eps = mean_all + white @ L_within.T
    elif mode == 'pooled_emp':
        i = g.integers(0, len(EM), N); eps = EM[i] + np.exp(EL[i] / 2) * white
    elif mode == 'study_emp':
        i = g.choice(np.flatnonzero(s_tr == b), N); eps = EM[i] + np.exp(EL[i] / 2) * white
    elif mode == 'study_joint_gauss':
        from sklearn.covariance import LedoitWolf
        rows = np.flatnonzero(s_tr == b); r2 = np.random.default_rng(11 + b)
        Xb = np.concatenate([U[rows] + np.exp(ULV[rows] / 2) * r2.standard_normal(U[rows].shape), SAMP[rows]], 1)
        lw = LedoitWolf().fit(Xb)
        draw = lw.location_ + g.standard_normal((N, Xb.shape[1])) @ np.linalg.cholesky(lw.covariance_ + 1e-9 * np.eye(Xb.shape[1])).T
        z = m._apply_uz(torch.as_tensor(draw[:, :U.shape[1]], dtype=torch.float32), sb, sample=True)
        eps = draw[:, U.shape[1]:]
    elif mode == 'study_joint':
        i = g.choice(np.flatnonzero(s_tr == b), N)
        u = U[i] + np.exp(ULV[i] / 2) * g.standard_normal(U[i].shape)
        z = m._apply_uz(torch.as_tensor(u, dtype=torch.float32), sb, sample=True)
        eps = EM[i] + np.exp(EL[i] / 2) * white
    elif mode == 'recon':
        idx = np.flatnonzero((s == b) & test)
        rep = m.reconstruct_predictive(C[idx], st[idx], n_rep=int(np.ceil(N / len(idx))))   # rows' own depth
        c = rep.reshape(-1, rep.shape[-1])[:N]
        return (c / c.sum(-1, keepdim=True)).numpy()
    else:
        Xb = SAMP[s_tr == b]
        if mode == 'study_mean':
            eps = Xb.mean(0) + white @ L_within.T
        else:
            eps = Xb.mean(0) + white @ np.linalg.cholesky(np.cov(Xb, rowvar=False) + I).T
    p = m._tail(m._gated_props(z, sb, True, eps=torch.as_tensor(eps, dtype=torch.float32)))
    c = sample_counts(p, depth=m._resolve_depth(n=N, batch_id=int(b)))   # fixed, or the study's real depths
    return (c / c.sum(-1, keepdim=True).clamp_min(1)).numpy()


out = []
for b in batches:
    real = P[(s == b) & test]
    for mode in a.modes.split(','):
        gg = gen(int(b), mode)
        t = cd.debiased_terms(cd.to_space(real, 'clr'), cd.to_space(gg, 'clr'))
        out.append(dict(run=a.run, batch=int(b), mode=mode, d2=t['d2_off'], n2=t['n2_off'],
                        bc=energy_distance(real, gg, bray_curtis, 500, np.random.default_rng(b)),
                        real_rich=float((real > 0).sum(1).mean()), gen_rich=float((gg > 0).sum(1).mean()),
                        real_sib=sib_corr(real), gen_sib=sib_corr(gg), pa_align=pa_align(real, gg)))
pd.DataFrame(out).to_csv(a.out + ('_gen.csv' if not a.gen_only else '_gen_extra.csv'), index=False)
print('done', a.out)
