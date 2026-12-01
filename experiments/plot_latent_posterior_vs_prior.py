#!/usr/bin/env python
"""Where the posterior puts its mass vs where prior generation draws from.

Full healthy cohort, study-conditioned neural checkpoints (factorial), one seed.
Panels: DM u-space, LTN u-space, LTN residual eps-space. In each, one posterior
draw per HELD-OUT TEST row in the plot (training rows define the PCA and support reference) (the aggregate posterior: what reconstruction decodes),
projected on its own top-2 principal components, with prior draws (what prior
generation decodes) projected the same way and drawn as density contours.

Two numbers per panel, computed in the FULL space, not the 2-D projection:
  study readout   balanced accuracy of a 5-fold logistic regression predicting
                  the study from posterior means, as a multiple of chance
  prior off-support  share of prior draws farther from every posterior draw
                  than 95% of posterior draws are from their nearest neighbour

    python experiments/plot_latent_posterior_vs_prior.py [--seed 0]
"""
import argparse, csv, hashlib, json, logging, sys
from collections import OrderedDict
from pathlib import Path
import numpy as np, pandas as pd, torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import balanced_accuracy_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'experiments')]
import evaluate_cov_frobenius as cov

ap = argparse.ArgumentParser(); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--out-dir', type=Path, default=ROOT / 'outputs/thesis_supplements/figures')
ap.add_argument('--models', default='', help="'label::run_dir;label::run_dir' (default: factorial DM and LTN)")
ap.add_argument('--stem', default='latent_uz_posterior_vs_prior')
ap.add_argument('--posterior-split', choices=['test', 'train'], default='test')
ap.add_argument('--title', default='Healthy cohort (36 studies), study-conditioned fits: posterior (reconstruction) vs prior (generation)')
a = ap.parse_args(); a.out_dir.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(1); torch.manual_seed(0); rng = np.random.default_rng(0)

INK, INK2, MUTED, SURFACE = '#0b0b0b', '#52514e', '#898781', '#fcfcfb'
HIGHLIGHT = ['#2a78d6', '#eb6834', '#1baf7a']          # categorical slots 1-3
OTHER = '#7d52c7'                                       # remaining studies: purple, distinct from slots 1-3
import matplotlib.patheffects as pe
from matplotlib.colors import to_rgb


def dark(color, f=0.35):
    """The colour mixed toward black by f (contours drawn over same-colour points)."""
    return tuple(c * (1 - f) for c in to_rgb(color))
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12, 'text.color': INK,
                     'axes.edgecolor': '#c3c2b7', 'axes.labelcolor': INK2, 'xtick.color': MUTED,
                     'ytick.color': MUTED, 'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE,
                     'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})

PLAN = {(r['family'], r['study'], r['decoder'], int(r['seed'])): r['run_dir'] for r in
        csv.DictReader((ROOT / 'experiments/full_healthy_factorial_runs.tsv').open(), delimiter='\t')}
args = argparse.Namespace(tail_temp=1., tail_cutoff=.001, min_batch_n=15, require_holdout=True)
cache = globals().get('SHARED_BUNDLE_CACHE', OrderedDict())
log = logging.getLogger('latent')
models, LABELS, provenance = {}, {}, []
SPEC = ([tuple(x.split('::', 1)) for x in a.models.split(';')] if a.models else
        [('dm', PLAN[('dm', 'on', 'neural', a.seed)]), ('ltn', PLAN[('ltn', 'on', 'neural', a.seed)])])
for key, run in SPEC:
    m, bundle, batches, _, cfg, test = cov.load_run(ROOT / run, cache, args, log)
    split_meta = json.loads((ROOT / run / 'holdout_split.json').read_text())
    sample_ids = np.asarray(bundle['metadata'].index).astype(str)
    test_digest = hashlib.sha1('\n'.join(sorted(sample_ids[test])).encode()).hexdigest()
    assert test_digest == split_meta['test_ids_sha1'], 'Held-out IDs differ from checkpoint split'
    current = (bundle['dataset'].counts, bundle['dataset'].b_n, test)
    if models:
        assert torch.equal(current[0], reference[0]), 'Models use different counts'
        assert torch.equal(current[1], reference[1]), 'Models use different study labels'
        assert np.array_equal(current[2], reference[2]), 'Models use different test splits'
    reference = current
    models[key] = m
    LABELS[key] = {'dm': 'DM', 'ltn': 'LTN'}.get(key, key)
    provenance.append(dict(label=LABELS[key], run_dir=str(run),
        checkpoint_sha256=hashlib.sha256((ROOT / run / 'best_model.pt').read_bytes()).hexdigest(),
        posterior_split_plotted=a.posterior_split, posterior_reference_rows='training + test; internal validation excluded', n_test=int(test.sum()), test_ids_sha1=test_digest,
        u_prior=cfg.get('u_prior', 'standard'), latent_dim=cfg['latent_dim'],
        beta=cfg['beta'], beta_schedule=cfg.get('beta_schedule', 'linear'),
        beta_scope=cfg.get('beta_scope', 'joint'),
        beta_start=cfg.get('beta_start'), beta_hold_epochs=cfg.get('beta_hold_epochs'),
        beta_ladder_epochs_per_decade=cfg.get('beta_ladder_epochs_per_decade'),
        kl_z_weight=cfg.get('kl_z_weight', 0), loss_mode=cfg.get('loss_mode', 'elbo'),
        count_depth=cfg['count_depth'], uz_type=cfg.get('uz_type'),
        config=cfg, train_seed=cfg.get('train_seed', cfg.get('seed')),
        posterior_sampler='_posterior -> _reparam_q (model posterior family)'))
assert len(models) == 2, 'Provide two models for the four-panel layout'
C = bundle['dataset'].counts; st = bundle['dataset'].b_n; s = st.numpy()
# Recreate the actual early-stopping split; validation rows are not labelled
# as training points. This is the same iid split as train_treevae.py.
assert cfg.get('sample_mode', 'iid') == 'iid'
non_test = np.flatnonzero(~test)
n_val = int(len(non_test) * cfg['val_frac'])
split_rng = torch.Generator().manual_seed(cfg.get('train_seed', cfg['seed']))
permutation = torch.randperm(len(non_test), generator=split_rng).numpy()
train_rows = non_test[permutation[:len(non_test)-n_val]]
validation_rows = non_test[permutation[len(non_test)-n_val:]]
test_rows = np.flatnonzero(test)
eval_rows = np.concatenate([train_rows, test_rows])
is_test = np.r_[np.zeros(len(train_rows), dtype=bool), np.ones(len(test_rows), dtype=bool)]
study_labels = s[eval_rows]
plot_mask = ~is_test if a.posterior_split == 'train' else is_test
plot_rows = train_rows if a.posterior_split == 'train' else test_rows
split_name = 'Training' if a.posterior_split == 'train' else 'Held-out test'
assert not test[train_rows].any() and test[test_rows].all()
assert not np.isin(eval_rows, validation_rows).any()
assert len(set(eval_rows)) == len(eval_rows)
for record in provenance:
    config = record['config']
    assert config.get('train_seed', config['seed']) == cfg.get('train_seed', cfg['seed'])
    assert config['val_frac'] == cfg['val_frac']

study_col = bundle['metadata'][cfg.get('batch_col', 'study_name')].to_numpy()
names = {int(b): str(study_col[np.flatnonzero(s == b)[0]]) for b in np.unique(s)}
top3 = np.argsort(np.bincount(study_labels))[::-1][:3]


@torch.no_grad()
def spaces(fam):
    m = models[fam]; out = {}
    h = torch.cat([m._enc_hidden(C[i], st[i]) for i in np.array_split(eval_rows, 20)])
    mu, lv, factor = m._posterior(h)
    u_post = m._reparam_q(mu, lv, factor)
    u_prior = m.sample_u_prior(len(eval_rows), 'cpu')
    if getattr(m, 'u_dirichlet', None) is not None:
        for draws in (u_post, u_prior):
            assert torch.all(draws >= 0) and torch.allclose(
                draws.sum(-1), torch.ones(len(draws)), atol=1e-5), 'Invalid simplex draw'
    out['u'] = (mu.numpy(), u_post.numpy(), u_prior.numpy())
    # z = u + g(u, s): posterior through the study map with each row's own study;
    # prior draws get the same per-study mix (u ~ p(u), mapped under the row's study).
    s_t = st[eval_rows]
    out['z'] = (m._apply_uz(mu, s_t, h=h, posterior=True, sample=False).numpy(),
                m._apply_uz(u_post, s_t, h=h, posterior=True, sample=True).numpy(),
                m._apply_uz(u_prior, s_t, sample=True).numpy())
    if getattr(m, 'psi_residual', None) is not None:
        res = m.psi_residual; em, el = res.posterior(h)
        out['eps'] = (em.numpy(), (em + torch.exp(el / 2) * torch.randn_like(em)).numpy(),
                      res.sample_prior(len(eval_rows), 'cpu').numpy())
    return out


def study_readout(means):
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0))
    labels = study_labels[plot_mask]
    pred = cross_val_predict(clf, means[plot_mask], labels, cv=StratifiedKFold(5, shuffle=True, random_state=0))
    return balanced_accuracy_score(labels, pred) * len(np.unique(labels))


def off_support(post, prior, n=4000):
    P = post[rng.choice(len(post), min(n, len(post)), replace=False)]
    Q = prior[rng.choice(len(prior), min(n, len(prior)), replace=False)]
    nn = NearestNeighbors(n_neighbors=2).fit(P)
    d_pp = nn.kneighbors(P)[0][:, 1]                 # nearest OTHER posterior draw
    d_qp = nn.kneighbors(Q, n_neighbors=1)[0][:, 0]
    return float((d_qp > np.quantile(d_pp, .95)).mean())


panels = [(k, sp, f'{LABELS[k]}: ' + ('latent u (shared)' if sp == 'u' else 'latent z = u + g(u, s)'))
          for k in models for sp in ('u', 'z')]
cachesp = {k: spaces(k) for k in models}
fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.5), layout='constrained')
axes = axes.ravel()
rows = []
for ax, (fam, sp, title) in zip(axes, panels):
    means, post, prior = cachesp[fam][sp]
    pca = PCA(2).fit(post[~is_test]); P2, Q2 = pca.transform(post), pca.transform(prior)
    ev = pca.explained_variance_ratio_ * 100
    # Include every study cluster and plotted sample; percentile clipping can
    # hide an entire small study when the conditional map collapses its rows.
    extent = np.vstack([P2, Q2])
    lo, hi = extent.min(0), extent.max(0)
    padding = .06 * np.maximum(hi - lo, 1e-8)
    lo, hi = lo - padding, hi + padding
    groups = [(~np.isin(study_labels, top3), OTHER,
               f'Other {len(np.unique(study_labels)) - len(top3)} studies')]
    groups += [(study_labels == b, HIGHLIGHT[k], names[b]) for k, b in enumerate(top3)]
    for selected, color, label in groups:
        ax.scatter(*P2[selected & plot_mask].T, s=8, c=color, alpha=.60, lw=0,
                   rasterized=True, label=label)
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 120), np.linspace(lo[1], hi[1], 120))

    def regions(points, color, lw=2.4):
        # Highest-density 50% / 90% regions calibrated on the draws themselves,
        # including those outside the displayed window (no clipped-grid renormalization).
        # Darkened colour + white outline so the rings read on top of same-colour points.
        kde = gaussian_kde(points.T)
        dens = kde(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
        levels = sorted(set(np.quantile(kde(points.T), [.1, .5])))
        cs = ax.contour(gx, gy, dens, levels=levels, colors=[dark(color)], linewidths=lw,
                        linestyles=['--', '-'][:len(levels)])
        cs.set(path_effects=[pe.withStroke(linewidth=lw + 2.2, foreground='white')])

    if sp == 'z':
        # z = u + g(u, s) depends on the study, so generated (prior) draws get
        # regions for all studies (colour of the other-study points) and for each
        # highlighted study (its own colour).
        regions(Q2, OTHER)
        ax.plot([], [], color=dark(OTHER), lw=2.4, label='Generated z, all studies: 50% / 90% region (solid / dashed)')
        for k, b in enumerate(top3):
            regions(Q2[study_labels == b], HIGHLIGHT[k])
        ax.plot([], [], color=dark(HIGHLIGHT[0]), lw=2.4, label='Generated z, each highlighted study: same, in its color')
    else:
        # u ~ p(u) does not depend on the study: one region for the shared prior.
        regions(Q2, INK)
        ax.plot([], [], color=INK, lw=2.4, label='Prior draws of u: 50% / 90% region (solid / dashed)')
    ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), xticks=[], yticks=[],
           xlabel=f'PC1 of training posterior ({ev[0]:.0f}% var.)', ylabel=f'PC2 ({ev[1]:.0f}% var.)')
    ax.set_title(title, loc='left', fontsize=15, color=INK)
    ro, osup = study_readout(means), off_support(post[~is_test], prior)
    ax.text(.02, .98, f'{split_name.lower()} study readout: {ro:.1f}× chance\nprior off training support: {100 * osup:.0f}%',
            transform=ax.transAxes, va='top', ha='left', fontsize=11.5, color=INK2,
            bbox=dict(facecolor=SURFACE, edgecolor='none', alpha=.85, pad=2))
    rows.append(dict(seed=a.seed, family=fam, run_dir=dict(SPEC)[fam], space=sp,
                     n_posterior=len(plot_rows), n_training_plotted=(len(train_rows) if a.posterior_split == 'train' else 0), n_test_plotted=(len(test_rows) if a.posterior_split == 'test' else 0), n_training_reference=len(train_rows), n_test=len(test_rows), n_validation_excluded=len(validation_rows), dim=post.shape[1], study_readout_x_chance=ro,
                     prior_off_support=osup, pc1_var=ev[0], pc2_var=ev[1]))
h, l = [], []
for ax_ in axes:                          # panels carry different contour / marker entries
    for hh, ll in zip(*ax_.get_legend_handles_labels()):
        if ll not in l:
            h.append(hh); l.append(ll)
fig.legend(h, l, loc='lower center', ncol=3, frameon=False, fontsize=11, bbox_to_anchor=(.5, -.07), markerscale=2.5)
fig.suptitle(a.title + (' | ' + split_name + ' samples' if split_name.lower() not in a.title.lower() else ''),
             x=.01, ha='left', fontsize=14, color=INK2)
stem = a.out_dir / f'{a.stem}_s{a.seed}'
fig.savefig(stem.with_suffix('.png'), dpi=160, bbox_inches='tight'); fig.savefig(stem.with_suffix('.pdf'), bbox_inches='tight')
pd.DataFrame(rows).to_csv(stem.with_suffix('.csv'), index=False)
stem.with_suffix('.json').write_text(json.dumps(dict(models=provenance,
    rng_seed=0, fit_seed=a.seed, posterior_rows=split_name.lower() + ' rows only (plotted)',
    pca_fit_rows='training posterior draws only', study_readout_rows='5-fold probe CV within ' + split_name.lower() + ' rows',
    off_support_reference='training posterior draws', n_training_plotted=(len(train_rows) if a.posterior_split == 'train' else 0), n_test_plotted=(len(test_rows) if a.posterior_split == 'test' else 0), n_training_reference=len(train_rows), n_test=len(test_rows), n_validation_excluded=len(validation_rows),
    posterior_draws_per_row=1, prior_draws=len(eval_rows),
    density_contours='Projected prior KDE density quantiles 0.1 (90%) and 0.5 (50%)',
    n_studies=len(np.unique(study_labels)), test_ids_sha1=test_digest, n_posterior_rows=len(plot_rows), same_counts_studies_and_test_split=True), indent=2) + '\n')
plt.close(fig)
print(pd.DataFrame(rows).round(3).to_string(index=False)); print(stem.with_suffix('.png'))
