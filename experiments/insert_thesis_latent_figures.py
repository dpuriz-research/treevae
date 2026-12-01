#!/usr/bin/env python
"""Insert only the requested latent figures and their factual captions."""
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROJECT = ROOT / 'overleaf_upload/thesis'
ASSETS = PROJECT / 'thesis_assets'
OUT = ROOT / 'outputs/thesis_latent_20261110'


def figure(stem, label, caption, short):
    assert (ASSETS / (stem + '.pdf')).exists(), stem
    return '\n'.join([r'\begin{figure}[!htp]', r'\centering',
        r'\includegraphics[width=\textwidth]{thesis_assets/' + stem + '.pdf}',
        r'\caption[' + short + ']{' + caption + '}',
        r'\label{' + label + '}', r'\end{figure}', ''])


def main():
    selections = json.loads((OUT / 'beta_figure_selection.json').read_text())
    common = (r'Posterior draws (points) and projected prior KDE 50\%/90\% regions '
              r'(solid/dashed) for neural DTM (top) and LTN (bottom), healthy cMD '
              r'(36 studies), seed 0. Each non-test sample (training and validation) '
              r'contributes one posterior draw; colours highlight the three largest studies. '
              r'Panels use posterior PCA; full-space study readout and prior off-support '
              r'follow \Cref{fig:latent-uz}. ')
    loss = ''
    for weight in [1, 10]:
        loss += figure(f'latent_uz_lambda{weight}', f'fig:latent-uz-lambda{weight}',
            common + r'Both models use a fixed standard-normal $u$ prior, $\beta=1$, and '
            r'$\lambda_z=' + str(weight) + r'$. The fits use the loss-comparison configurations '
            r'of \Cref{tab:sec331-loss}; the LTN checkpoint is a seed-0 refit of that configuration.',
            r'Latent posterior and prior at $\lambda_z=' + str(weight) + '$.')
    prior = figure('latent_uz_prior_dirichlet', 'fig:latent-uz-prior-dirichlet',
        common + r'Both models use a learned Dirichlet prior and a Dirichlet variational posterior '
        r'with ten simplex coordinates, with $\beta=1$. Posterior draws are sampled from '
        r'the fitted Dirichlet distribution. The fits use the learned-Dirichlet configurations '
        r'of \Cref{tab:sec331-prior}; LTN is refitted at seed 0.',
        'Latent posterior and prior with a learned Dirichlet prior.')
    prior += figure('latent_uz_prior_mog', 'fig:latent-uz-prior-mog',
        common + r'Both models use a learned ten-component diagonal Gaussian mixture prior '
        r'in 16 latent coordinates, with $\beta=1$, and Gaussian variational posteriors. '
        r'The fits use the mixture-prior configurations of \Cref{tab:sec331-prior}; '
        r'LTN is refitted at seed 0.',
        'Latent posterior and prior with a Gaussian mixture prior.')
    beta = ''
    for prior_name, display in [('gaussian', 'Gaussian'), ('mog10', 'MoG(10)'), ('dirichlet', 'Dirichlet')]:
        choice = selections[prior_name]
        first, last = f'{choice["start"]:g}', f'{choice["target"]:g}'
        if first == last:
            schedule = r'$\beta=' + last + '$'
        else:
            schedule = (r'$\beta:' + first + r'\to ' + last + '$, holding the initial weight for ' +
                str(choice['hold_epochs']) + ' epochs and descending at ' +
                str(choice['epochs_per_decade']) + ' epochs per decade')
        seeds = choice.get('seeds', list(range(5)))
        n_schedules = choice['candidate_schedules']
        selection = (r'The LTN schedule minimizes mean validation prior Bray--Curtis energy '
            f'among {n_schedules} schedules on {len(seeds)} common seeds; '
            r'held-out test scores are excluded from this ranking. ')
        if choice['selection_status'] != 'complete':
            selection += (r'The choice is provisional: only seeds ' + ', '.join(map(str, seeds)) +
                          r' are complete across all schedules. ')
        caption = common + f'Both models use a learned {display} latent prior with 16 coordinates. '
        caption += (
            r'DTM remains the matched $\beta=1$ reference; LTN uses ' + schedule + '. ' +
            selection + r'The adaptive search is exploratory; this is the best observed setting.')
        if prior_name == 'dirichlet':
            caption += ' Dirichlet fits use Dirichlet variational posteriors.'
        beta += figure(f'latent_uz_beta_{prior_name}', f'fig:latent-uz-beta-{prior_name}', caption,
            f'Latent posterior and prior after selecting the LTN KL schedule ({display}).')
    for name, body in [('latent_loss_figures.tex', loss), ('latent_prior_figures.tex', prior),
                       ('latent_beta_figures.tex', beta)]:
        from table_captions import apply as apply_captions  # author-approved captions by label
        (ASSETS / name).write_text(apply_captions(body))
    path = PROJECT / 'thesis.tex'
    before = path.read_text()
    # The thesis may be edited while fits run. Use the latest source, retaining
    # those concurrent edits, and snapshot this insertion transaction separately.
    transaction = OUT / 'before_insertion'
    transaction.mkdir(exist_ok=True)
    if not (transaction / 'thesis.tex').exists():
        shutil.copy2(path, transaction / 'thesis.tex')
    updated = before
    for heading, input_name in [
        (r'\subsubsection{Choice of Prior}', 'latent_loss_figures.tex'),
        (r'\subsubsection{Random Effect Amortization}', 'latent_prior_figures.tex'),
        (r'\subsection{Implementation Details}', 'latent_beta_figures.tex')]:
        command = r'\input{thesis_assets/' + input_name + '}'
        if command in updated:
            continue
        stop = updated.index(heading)
        barrier = updated.rfind(r'\FloatBarrier', 0, stop)
        assert barrier > 0
        updated = updated[:barrier] + command + '\n' + updated[barrier:]
    # Removing our three inserted lines must recover the author's exact source.
    restored = updated
    original = before
    for name in ['latent_loss_figures.tex', 'latent_prior_figures.tex', 'latent_beta_figures.tex']:
        restored = restored.replace(r'\input{thesis_assets/' + name + '}\n', '')
        original = original.replace(r'\input{thesis_assets/' + name + '}\n', '')
    assert restored == original, 'Author source changed; inspect before inserting figures'
    assert path.read_text() == before, 'Source changed during insertion; retry on latest source'
    path.write_text(updated)
    (OUT / 'insertion_audit.json').write_text(json.dumps(dict(
        figures_added=7, author_prose_preserved=True,
        before_sha256=hashlib.sha256(original.encode()).hexdigest(),
        after_sha256=hashlib.sha256(updated.encode()).hexdigest(),
        added_inputs=['latent_loss_figures.tex', 'latent_prior_figures.tex', 'latent_beta_figures.tex']), indent=2) + '\n')


if __name__ == '__main__':
    main()
