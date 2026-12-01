#!/usr/bin/env python
"""Author-approved table and figure captions, keyed by LaTeX label.

Captions say what a table shows -- data, rows, columns, what each entry is,
uncertainty, and what bold means -- and leave interpretation to the prose.
Renderers call ``apply`` just before writing, so a re-render keeps these
captions; ``python experiments/table_captions.py`` applies them to every table
file the thesis includes (run it after any script that rewrites tables).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
THESIS = ROOT / 'overleaf_upload/thesis'

_ENTRY = (r'Each entry is prior generation / posterior reconstruction, mean $\pm$ 95\% CI '
          r'over five held-out seeds; lower is better and bold marks the lowest mean')
_DP = r'$D_p$ is the raw covariance distance on proportions.'

#: label -> (short title for the list of tables, full caption)
CAPTIONS = {
    'tab:dataset-comparison': (
        'Post-QC cMD and HMC sample sets.',
        r'Post-QC cMD and HMC sample sets, before donor de-duplication and fitting. '
        r'Diversity and sparsity are equal-weight means over studies.'),
    'tab:cohorts': (
        'Fitted cohorts.',
        r'Fitted cohorts and their broader QC sets. \textit{All} columns skip the study-size and '
        r'cohort filters; Bray--Curtis and $R^2$ use 2,000 samples.'),
    'tab:sec331-likelihood': (
        'Likelihood comparison.',
        r'Likelihoods across the five cohorts, in blocks for Bray--Curtis, raw covariance distance '
        r'$D_p$ and richness RMSE. ' + _ENTRY + '.'),
    'tab:sec331-conditioner-selected': (
        'Selected batch-residual maps.',
        r'Batch-residual map chosen for each likelihood and cohort (the simplest map within 10\% of '
        r'the best prior Bray--Curtis), with its scores. ' + _ENTRY + '. ' + _DP),
    'tab:sec331-conditioner-grid': (
        'Likelihood by batch-residual map.',
        r'Each likelihood with each batch-residual map $g^{u\to z}$ (MLP omitted). ' + _ENTRY
        + r' within each likelihood. ' + _DP
        + r' Rows are a subset of the settings evaluated; bold refers to all of them.'),
    'tab:sec331-covariance-grid': (
        'Output-covariance structure.',
        r'Output-covariance structure $\Sigma$ for the Gaussian likelihoods, with DTM as reference; graphical-lasso '
        r'(GL) penalties $\lambda=1$ and 100 bracket the range. '
        + _ENTRY + r' within each likelihood. ' + _DP
        + r' Rows are a subset of the settings evaluated; bold refers to all of them.'),
    'tab:sec331-hetero-grid': (
        'Constant versus sample-dependent output covariance.',
        r'Constant versus sample-dependent (heteroscedastic) output covariance, with DTM as reference. '
        + _ENTRY + r' within each likelihood. ' + _DP),
    'tab:sec331-tailtemp': (
        'Tail-only temperature at generation.',
        r'Tail-only temperature applied at generation: temperature $T$ and cutoff $c$, with $T=1$ the '
        r'trained model; a mild and a strong setting. Rows are grouped by cohort. ' + _ENTRY
        + r' within each likelihood and cohort. ' + _DP
        + r' Rows are a subset of the settings evaluated; bold refers to all of them.'),
    'tab:sec331-loss': (
        'Loss-function comparison.',
        r'Plain ELBO, MrVI latent penalty $\lambda_z\in\{0.1,10\}$ and a cyclical KL weight, for DTM, LTN and '
        r'PLN--Tree, grouped by cohort. '
        + _ENTRY + r' within each likelihood and cohort. ' + _DP
        + r' Rows are a subset of the settings evaluated; bold refers to all of them.'),
    'tab:sec331-prior': (
        'Latent-prior comparison.',
        r'Prior on $u$: standard normal, learned 10-component mixture, or learned Dirichlet, grouped by '
        r'cohort. ' + _ENTRY + r' within each likelihood and cohort. ' + _DP),
    'tab:sec331-amort': (
        'Random-effect amortization.',
        r'How the study effect enters the decoder: $u\to z$ conditioner, MLP-direct, or a deterministic '
        r'control, grouped by cohort. ' + _ENTRY + r' within each likelihood and cohort. ' + _DP),
    'tab:new-threshold': (
        'Read depth and probability cutoff at generation.',
        r'Fixed read depth and probability cutoff $c$ applied at generation, healthy cMD, prior '
        r'generation, DTM and LTN: cutoffs at 100k reads, and depth without a cutoff. Mean $\pm$ 95\% CI over five held-out seeds; $F_p$ is the normalized covariance '
        r'distance on proportions.'),
    'tab:higher-beta': (
        'KL-weight schedules for LTN.',
        r'KL-weight schedules for LTN on the pooled healthy cohort, with DTM at $\beta=1$ as reference. '
        r'Schedules go from the starting to the final $\beta$, holding for the stated epochs and then '
        r'decaying at the stated epochs per decade; $\beta=c$ rows ramp up to a constant $c$. BC is prior generation / posterior reconstruction; '
        r'covariance $F_p$ (normalized, proportions) and richness RMSE are prior generation. Mean $\pm$ '
        r'95\% CI over seeds 0--3. $^{\dagger}$: selected schedule, the lowest validation prior BC among '
        r'Gaussian schedules whose validation reconstruction is at most 1.5 times that of $\beta=1$.'),
    'tab:gibbs-vae-three': (
        'Pooled VAEs versus single-study Bayesian samplers.',
        r'Pooled healthy-cohort VAEs versus single-study Bayesian samplers: prior generation on the '
        r'held-out samples of LifeLinesDeep\_2016, the largest healthy study. Mean $\pm$ 95\% CI over seeds 0--2. $F_p$: '
        r'normalized covariance distance on proportions. DTM VAE uses $\beta=1$; LTN VAE is standard LTN with a constant $\beta=2$.'),
    'tab:gibbs-runtime': (
        'Bayesian sampler run time.',
        r'Run time of the single-study Bayesian samplers on LifeLinesDeep\_2016, mean $\pm$ 95\% CI over seeds 0--2. Fitting '
        r'sums two chains including burn-in (6,000 iterations for DM and DTM, 10,000 for LTN); '
        r'generation is 500 samples on four CPU threads.'),
    'tab:single-study-decoders': (
        'Single-study models with and without a neural decoder.',
        r'Single-study prior generation with a neural (MLP) or no mean decoder, on matched held-out samples '
        r'of LifeLinesDeep\_2016. Mean $\pm$ 95\% CI over seeds 0--2. DTM uses $\beta=1$; LTN uses the '
        r'$1000\to50$ KL schedule (these fits predate the final selection). $F_p$ is the normalized covariance distance on proportions.'),
    'tab:training-inference-timing': (
        'Training and generation time by likelihood.',
        r'Training and generation time by likelihood: pooled healthy cohort, seed 0, four CPU threads. '
        r'Training is one run, stopped at the stated epoch; generation is the mean $\pm$ 95\% CI of three '
        r'calls producing 500 samples.'),
}

#: Figure captions. The main latent figure describes the plot once; the variants
#: say only what differs.
_LATENT = r"As in \Cref{fig:latent-uz}, "
FIGURES = {
    'fig:eda-sparsity': (
        'Sparsity in cMD and HMC.',
        r'Sparsity, cMD (top) and HMC (bottom). Left: per-sample richness by study, ordered by median '
        r'(band: interquartile range; bars: study size, right axis). Right: taxa by prevalence over the cohort '
        r'(band: interquartile range across studies).'),
    'fig:eda-within-between': (
        'Within- versus between-study dissimilarity.',
        r'Mean Bray--Curtis dissimilarity within each study against that between the study and all others. '
        r'One point per study, area proportional to its samples; dashed line: equality.'),
    'fig:eda-variance': (
        'Variance explained by each covariate.',
        r'PERMANOVA $R^{2}$ on Bray--Curtis dissimilarity for each recorded covariate. Dark rule: mean over 30 '
        r'permutations of the covariate labels.'),
    'fig:latent-uz': (
        'Posterior and prior in the latent space.',
        r'Posterior draws and prior in the latent space, healthy cMD (36 studies), seed 0: DTM (top) and LTN '
        r'(bottom), neural decoder, learned Gaussian prior. Points: one posterior draw per training sample, '
        r'coloured for the three largest studies and in one colour for the other 33. Contours: 50\% (solid) and '
        r'90\% (dashed) of prior draws. Axes: top two principal components of the posterior draws. Study readout: '
        r'balanced accuracy of predicting study from the posterior means, as a multiple of chance. Prior '
        r'off-support: share of prior draws farther from the posterior draws than the posterior\textquotesingle s '
        r'own 95th-percentile nearest-neighbour distance.'),
    'fig:latent-uz-lambda1': (
        r'Latent space, MrVI penalty $\lambda_z=1$.',
        _LATENT + r'with a standard-normal prior on $u$, $\beta=1$ and MrVI penalty $\lambda_z=1$ '
        r'(\Cref{tab:sec331-loss}).'),
    'fig:latent-uz-lambda10': (
        r'Latent space, MrVI penalty $\lambda_z=10$.',
        _LATENT + r'with a standard-normal prior on $u$, $\beta=1$ and MrVI penalty $\lambda_z=10$ '
        r'(\Cref{tab:sec331-loss}).'),
    'fig:latent-uz-prior-dirichlet': (
        'Latent space, learned Dirichlet prior.',
        _LATENT + r'with a learned Dirichlet prior on $u$ (10 simplex coordinates, Dirichlet posterior) and '
        r'$\beta=1$ (\Cref{tab:sec331-prior}).'),
    'fig:latent-uz-prior-mog': (
        'Latent space, learned Gaussian-mixture prior.',
        _LATENT + r'with a learned 10-component Gaussian-mixture prior on $u$ and $\beta=1$ '
        r'(\Cref{tab:sec331-prior}).'),
    'fig:latent-uz-beta-gaussian': (
        'Latent space after KL annealing, Gaussian prior.',
        _LATENT + r'with a learned Gaussian prior; DTM at $\beta=1$, LTN with the selected schedule $1000\to10$ '
        r'(\Cref{tab:higher-beta}).'),
    'fig:latent-uz-beta-mog10': (
        'Latent space after KL annealing, mixture prior.',
        _LATENT + r'with a learned 10-component Gaussian-mixture prior; DTM at $\beta=1$, LTN annealed '
        r'$10000\to100$, the best of 14 schedules on validation prior Bray--Curtis.'),
    'fig:latent-uz-beta-dirichlet': (
        'Latent space after KL annealing, Dirichlet prior.',
        _LATENT + r'with a learned Dirichlet prior; DTM at $\beta=1$, LTN annealed $10000\to100$, the best of 14 '
        r'schedules on validation prior Bray--Curtis (provisional: seeds 0--1 only).'),
}
CAPTIONS.update(FIGURES)


#: Captions as edited directly in thesis/ (synced 2026-11-11), adopted so the map does not revert them;
#: fig:latent-uz also describes the generated-draw regions added to its z panels.
CAPTIONS.update({
    'tab:sec331-prior': ('Latent-prior comparison.',
        'Prior on $u$: standard normal; Gaussian prior (learned mean and diagonal variance); learned 10-component mixture; VampPrior; fixed Dirichlet; Dirichlet prior (learned concentration); Dirichlet VampPrior; grouped by cohort. Each entry is prior generation / posterior reconstruction, mean $\\pm$ 95\\% CI over five held-out seeds; lower is better and bold marks the lowest mean within each likelihood and cohort. $D_p$ is the raw covariance distance on proportions.'),
    'fig:latent-uz': ('Posterior and prior in the latent space.',
        'Posterior draws and prior in the latent space, healthy cMD (36 studies), seed 0: DTM (top) and LTN (bottom), neural decoder, Gaussian prior. Points: posterior draws for held-out test samples, colored by study. Contours: 50\\% (solid) and 90\\% (dashed) regions of generated draws.'),
    'fig:latent-uz-prior-dirichlet': ('Latent space, Dirichlet prior.',
        'As in \\Cref{fig:latent-uz}, with the Dirichlet prior on $u$ (learned concentration, 10 simplex coordinates, Dirichlet posterior) and $\\beta=1$ (\\Cref{tab:sec331-prior}).'),
    'fig:latent-uz-beta-gaussian': ('Latent space after KL annealing, Gaussian prior.',
        'As in \\Cref{fig:latent-uz}, with the Gaussian prior; DTM at $\\beta=1$, LTN with $100\\to10$ (hold 300 epochs; 100 epochs/decade) (\\Cref{tab:higher-beta}). The mixture- and Dirichlet-prior versions are in \\Cref{app:latent-figures}.'),
    'fig:latent-uz-beta-dirichlet': ('Latent space after KL annealing, Dirichlet prior.',
        'As in \\Cref{fig:latent-uz}, with the Dirichlet prior; DTM at $\\beta=1$, LTN annealed $10000\\to100$, the best of 14 schedules on validation prior Bray--Curtis (provisional: seeds 0--1 only).'),
})

#: Concise captions (2026-11-11), overriding everything above.
CAPTIONS.update({
    'tab:sec331-conditioner-selected': ('Selected batch-residual maps.',
        'Selected batch-residual map per likelihood and cohort. Entries as in \\Cref{tab:sec331-likelihood}.'),
    'tab:sec331-conditioner-grid': ('Likelihood by batch-residual map.',
        'Likelihood by batch-residual map $g^{u\\to z}$. Entries as in \\Cref{tab:sec331-likelihood}.'),
    'tab:sec331-covariance-grid': ('Output-covariance structure.',
        'Output-covariance structure $\\Sigma$, with DTM for reference. Entries as in \\Cref{tab:sec331-likelihood}.'),
    'tab:sec331-hetero-grid': ('Constant versus sample-dependent output covariance.',
        'Constant versus sample-dependent output covariance, with DTM for reference. Entries as in \\Cref{tab:sec331-likelihood}.'),
    'tab:sec331-tailtemp': ('Tail temperature at generation.',
        'Tail temperature $T$ and cutoff $c$ at generation ($T=1$: trained model). Entries as in \\Cref{tab:sec331-likelihood}.'),
    'tab:sec331-loss': ('Loss-function comparison.',
        'Loss variants for DTM, LTN and PLN--Tree. Entries as in \\Cref{tab:sec331-likelihood}.'),
    'tab:sec331-prior': ('Latent-prior comparison.',
        'Prior on $u$. Entries as in \\Cref{tab:sec331-likelihood}.'),
    'tab:sec331-amort': ('Random-effect amortization.',
        'How the study effect enters the decoder. Entries as in \\Cref{tab:sec331-likelihood}.'),
    'tab:higher-beta': ('KL-weight schedules for LTN.',
        'KL-weight schedules for LTN on the healthy cohort, with DTM ($\\beta=1$) for reference. Hold / decay: epochs at the initial $\\beta$ / epochs per tenfold decrease. BC: prior / posterior; $F_p$ and richness: prior. Mean $\\pm$ 95\\% CI, seeds 0--3; $^{\\dagger}$: selected schedule.'),
    'tab:gibbs-vae-three': ('Pooled VAEs versus single-study Bayesian samplers.',
        'Pooled VAEs (DTM, $\\beta=1$; LTN, $\\beta$ annealed $100\\to10$) versus single-study Bayesian samplers on held-out LifeLinesDeep\\_2016 samples: prior generation, mean $\\pm$ 95\\% CI, seeds 0--2.'),
    'tab:single-study-decoders': ('Single-study models with and without a neural decoder.',
        'Single-study DTM ($\\beta=1$) and LTN ($100\\to10$; hold 300 epochs, 100 epochs/decade) with and without a neural decoder, LifeLinesDeep\\_2016: prior generation, mean $\\pm$ 95\\% CI, seeds 0--2.'),
})

for _label in ['tab:gibbs-vae-three', 'tab:single-study-decoders']:
    _short, _body = CAPTIONS[_label]
    _body = _body.replace(r'LTN, $\beta=2$', r'LTN, $100\to10$')
    _body = _body.replace(r'LTN ($1000\to50$)', r'LTN ($100\to10$)')
    CAPTIONS[_label] = (_short, _body)

# The main/diagnostic figures show held-out samples; training counterparts
# have their own appendix labels and captions.
for _label, (_short, _body) in list(CAPTIONS.items()):
    if _label.startswith('fig:latent-uz') and not _label.endswith('-training'):
        if not _short.startswith('Held-out'):
            _short = 'Held-out samples: ' + _short[0].lower() + _short[1:]
        if 'held-out test samples' not in _body.lower():
            _body = 'Held-out test samples. ' + _body
        if _label == 'fig:latent-uz-beta-dirichlet':
            _body = _body.replace('seeds 0--1 only', 'seeds 0--2 only')
        CAPTIONS[_label] = (_short, _body)


#: Training-sample versions of the latent figures (2026-11-11).
CAPTIONS.update({
    'fig:latent-uz-training': ('Training samples: posterior and prior in the latent space.',
        'As in \\Cref{fig:latent-uz}, with training samples.'),
    'fig:latent-uz-lambda1-training': ('Training samples: latent space, MrVI penalty $\\lambda_z=1$.',
        'As in \\Cref{fig:latent-uz-lambda1}, with training samples.'),
    'fig:latent-uz-prior-dirichlet-training': ('Training samples: latent space, Dirichlet prior.',
        'As in \\Cref{fig:latent-uz-prior-dirichlet}, with training samples.'),
    'fig:latent-uz-prior-mog-training': ('Training samples: latent space, learned Gaussian-mixture prior.',
        'As in \\Cref{fig:latent-uz-prior-mog}, with training samples.'),
    'fig:latent-uz-beta-gaussian-training': ('Training samples: latent space after KL annealing, Gaussian prior.',
        'As in \\Cref{fig:latent-uz-beta-gaussian}, with training samples.'),
    'fig:latent-uz-lambda10-training': ('Training samples: latent space, MrVI penalty $\\lambda_z=10$.',
        'As in \\Cref{fig:latent-uz-lambda10}, with training samples.'),
    'fig:latent-uz-beta-mog10-training': ('Training samples: latent space after KL annealing, mixture prior.',
        'As in \\Cref{fig:latent-uz-beta-mog10}, with training samples.'),
    'fig:latent-uz-beta-dirichlet-training': ('Training samples: latent space after KL annealing, Dirichlet prior.',
        'As in \\Cref{fig:latent-uz-beta-dirichlet}, with training samples.'),
})

#: Appendix table captions, shortened (2026-11-11).
CAPTIONS.update({
    'tab:higher-beta': ('KL-weight schedules for LTN.',
        'LTN KL schedules ($\\beta$ on $\\mathrm{KL}_u$ only) versus DTM ($\\beta=1$). Annealing: 300-epoch hold, then 100 epochs per decade; only MoG(10) is learned. Mean $\\pm$ 95\\% CI, seeds 0--2.'),
    'tab:sec331-likelihood': ('Likelihood comparison.',
        'Likelihoods across cohorts: Bray--Curtis, raw covariance distance $D_p$ and richness RMSE. Entries: prior / posterior, mean $\\pm$ 95\\% CI over five held-out seeds; bold: lowest mean.'),
    'tab:new-threshold': ('Read depth and probability cutoff.',
        'Read depth and probability cutoff $c$ at generation (healthy cMD, prior generation). Mean $\\pm$ 95\\% CI over five held-out seeds.'),
})

#: Captions written by Codex (refresh_u_only_latent_figures.py, 2026-11-11) for the
#: retrained fixed-prior / KL_u-only figures; kept verbatim so this map does not revert them.
CAPTIONS.update({
    'fig:latent-uz': ('Held-out samples: posterior and prior in the latent space.',
        'Held-out posterior draws and prior contours for DTM and LTN, with fixed isotropic Gaussian priors and $\\beta=1$. Contours enclose 50\\% (solid) and 90\\% (dashed) of prior draws.'),
    'fig:latent-uz-prior-dirichlet': ('Held-out samples: latent space, Dirichlet prior.',
        'Held-out posterior draws and prior contours for LTN at $\\beta=1$: fixed isotropic Gaussian versus fixed Dirichlet priors (16 latent coordinates).'),
    'fig:latent-uz-prior-mog': ('Held-out samples: latent space, learned Gaussian-mixture prior.',
        'Held-out posterior draws and prior contours for LTN at $\\beta=1$: a fixed isotropic Gaussian versus a learned 10-component Gaussian-mixture prior.'),
    'fig:latent-uz-beta-gaussian': ('Held-out samples: latent space after KL annealing, Gaussian prior.',
        'Held-out posterior draws and prior contours with fixed isotropic Gaussian priors: DTM at $\\beta=1$, LTN annealed $100\\to1$, with $\\beta$ weighting only $\\mathrm{KL}_u$ (\\Cref{tab:higher-beta}). Hold: 300 epochs; decay: 100 epochs per decade.'),
    'fig:latent-uz-beta-mog10': ('Held-out samples: latent space after KL annealing, mixture prior.',
        'Held-out posterior draws and prior contours for LTN with a learned 10-component Gaussian-mixture prior: constant $\\beta=1$ versus annealing $100\\to1$, with $\\beta$ weighting only $\\mathrm{KL}_u$. The annealed schedule minimizes validation prior Bray--Curtis among the three annealing settings (\\Cref{tab:higher-beta}). Hold: 300 epochs; decay: 100 epochs per decade.'),
    'fig:latent-uz-beta-dirichlet': ('Held-out samples: latent space after KL annealing, Dirichlet prior.',
        'Held-out posterior draws and prior contours for LTN with a fixed Dirichlet prior: constant $\\beta=1$ versus annealing $100\\to10$, with $\\beta$ weighting only $\\mathrm{KL}_u$. The annealed schedule minimizes validation prior Bray--Curtis among the three annealing settings (\\Cref{tab:higher-beta}). Hold: 300 epochs; decay: 100 epochs per decade.'),
})

def _group_end(s: str, i: int) -> int:
    depth = 0
    for j in range(i, len(s)):
        if s[j] == '{' and s[j - 1] != '\\':
            depth += 1
        elif s[j] == '}' and s[j - 1] != '\\':
            depth -= 1
            if depth == 0:
                return j + 1
    raise ValueError('unbalanced caption braces')


def apply(tex: str) -> str:
    """Replace each \\caption whose \\label is in CAPTIONS; anything else is untouched."""
    from table_rows import prune   # author-approved row selection, by label
    tex = prune(tex)
    out, pos = [], 0
    for m in re.finditer(r'\\caption(\[[^\]]*\])?\{', tex):
        if m.start() < pos:
            continue
        end = _group_end(tex, m.end() - 1)
        lab = re.match(r'\s*\\label\{([^}]*)\}', tex[end:end + 200])
        if lab and lab.group(1) in CAPTIONS:
            short, long = CAPTIONS[lab.group(1)]
            out += [tex[pos:m.start()], r'\caption[' + short + ']{' + long + '}']
            pos = end
    out.append(tex[pos:])
    return ''.join(out)


#: Both thesis copies: thesis/ is the primary one; overleaf_upload/thesis mirrors it.
ROOTS = (ROOT / 'thesis', ROOT / 'overleaf_upload/thesis')


def included_tables(root: Path = THESIS) -> list[Path]:
    tex = (root / 'thesis.tex').read_text()
    paths = []
    for m in re.finditer(r'\\(?:input|InputIfFileExists)\{([^}]*)\}', tex):
        p = m.group(1).replace(r'\resultsdir', 'thesis_assets/holdout')
        p = root / (p if p.endswith('.tex') else p + '.tex')
        if p.exists():
            paths.append(p)
    return paths


def main(paths):
    default = [f for root in ROOTS if (root / 'thesis.tex').exists()
               for f in [root / 'thesis.tex'] + included_tables(root)]
    for p in paths or default:
        p = Path(p)
        old = p.read_text()
        new = apply(old)
        if new != old:
            p.write_text(new)
            print('captions updated:', p.relative_to(ROOT) if p.is_relative_to(ROOT) else p)


if __name__ == '__main__':
    main(sys.argv[1:])
