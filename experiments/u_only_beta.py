"""Parallel small u-only beta sweeps across fixed and learned latent priors."""
import argparse
from collections import OrderedDict
import csv
import hashlib
import json
import logging
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'experiments')]
OUT = ROOT / 'outputs/u_only_beta_20261111'
CONFIGS = ROOT / 'configs/treevae/u_only_beta_20261111'
SCHEDULES = {'base': (1, 1), 'b100_to1': (100, 1),
             'b100_to10': (100, 10), 'b1000_to10': (1000, 10)}
GROUPS = [('dtm', 'gaussian'), ('ltn', 'dirichlet'), ('ltn', 'mog10')]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp.json')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def case(family, prior, arm, seed):
    tag = f'{family}_{prior}_{arm}_s{seed}'
    return dict(family=family, prior=prior, arm=arm, seed=seed,
                config=str((CONFIGS / (tag + '.json')).relative_to(ROOT)),
                run_dir=f'outputs/u_only_beta_20261111/runs/{tag}')


def emit(row):
    path = ROOT / row['config']
    source = ROOT / f'configs/treevae/full_healthy_factorial/cmd/s{row["seed"]}__healthy_{row["family"]}_studyon_neural.json'
    cfg = {k: v for k, v in json.loads(source.read_text()).items() if not k.startswith('_')}
    for key in ['beta_start', 'beta_hold_epochs', 'beta_ladder_epochs_per_decade',
                'eta_kl_anneal', 'eta_kl_weight', 'u_prior_components']:
        cfg.pop(key, None)
    start, target = SCHEDULES[row['arm']]
    cfg.update(out_dir=row['run_dir'], beta_scope='u', beta=float(target),
               beta_schedule='constant' if row['arm'] == 'base' else 'anneal_down',
               epochs=3000, free_bits=0., decoder='mlp',
               u_prior={'gaussian': 'standard', 'dirichlet': 'dirichlet',
                        'mog10': 'learned_mog'}[row['prior']])
    if row['prior'] == 'mog10':
        cfg['u_prior_components'] = 10
    if row['arm'] != 'base':
        cfg.update(beta_start=float(start), beta_hold_epochs=300,
                   beta_ladder_epochs_per_decade=100)
    cfg['_u_only_beta'] = dict(source=str(source.relative_to(ROOT)),
        family=row['family'], prior=row['prior'], arm=row['arm'],
        prior_trainable=row['prior'] == 'mog10')
    if path.exists():
        assert json.loads(path.read_text()) == cfg, path
    else:
        write_json(path, cfg)
    return cfg


def prepare():
    OUT.mkdir(exist_ok=True)
    rows = [case('ltn', 'gaussian', arm, seed)
            for arm in SCHEDULES for seed in range(3)]
    for row in rows:
        emit(row)
    write_json(OUT / 'gaussian_plan.json', rows)
    baselines = [case(f, p, 'base', s) for f, p in GROUPS for s in range(3)]
    for row in baselines:
        emit(row)
    write_json(OUT / 'transfer_baselines.json', baselines)
    write_json(OUT / 'protocol.json', dict(beta_scope='u', seeds=[0, 1, 2],
        gaussian_settings=list(SCHEDULES), transfer_groups=GROUPS,
        selection='Lowest mean validation prior Bray-Curtis energy among the three annealing schedules; baseline reported alongside. No test metric used.',
        hold_epochs=300, epochs_per_decade=100, max_epochs=3000,
        fixed_priors=['standard isotropic Gaussian', 'Dirichlet(1)'],
        learned_prior='10-component Gaussian mixture',
        baseline='constant beta=1 throughout training',
        covariance='Per-seed sum of off-diagonal Frobenius errors / sum of real off-diagonal norms, then seed mean and 95% t CI',
        test_protocol='500 minimum prior draws/study; 10 posterior draws/row, cap 300 rows/study; >=4 held-out rows/study'))
    print('Prepared 12 Gaussian fits and 9 matched transfer baselines.', flush=True)


def prepare_parallel():
    """Run the same grid on each prior without a selection/transfer dependency."""
    rows = [case('ltn', prior, arm, seed)
            for prior in ['dirichlet', 'mog10'] for arm in SCHEDULES
            for seed in range(3)]
    # A single fixed-Gaussian DTM reference, constant beta=1, on each split.
    rows += [case('dtm', 'gaussian', 'base', seed) for seed in range(3)]
    for row in rows:
        emit(row)
    write_json(OUT/'parallel_plan.json', rows)
    protocol = json.loads((OUT/'protocol.json').read_text())
    protocol.update(design='Same four LTN settings independently on all three priors; no transfer fits',
        transfer_groups=[], total_fits=39,
        selection='Per-prior validation ranking reported after all independent sweeps; no cross-prior transfer or test-based selection',
        reference='DTM, fixed isotropic Gaussian, constant beta=1; seeds 0--2')
    write_json(OUT/'protocol.json', protocol)
    print('Prepared 24 parallel prior fits and 3 DTM beta=1 references.', flush=True)


def score(row):
    import numpy as np
    import pandas as pd
    import torch
    import evaluate_cov_frobenius as C
    from evaluate_paper_metrics import energy_distance, bray_curtis
    from score_thesis_completion import validation
    torch.set_num_threads(4)
    run = ROOT / row['run_dir']
    dest = run / 'u_only_metrics.json'
    weight_hash = hashlib.sha256((run / 'best_model.pt').read_bytes()).hexdigest()
    if dest.exists() and json.loads(dest.read_text()).get('checkpoint_sha256') == weight_hash:
        return
    cache = OrderedDict()
    val = validation(run, cache)
    # Do not propagate the legacy squared covariance statistic into new tables.
    val.pop('cov_prop', None)
    write_json(run / 'u_only_validation.json', val)
    args = argparse.Namespace(tail_temp=1., tail_cutoff=.001,
                              min_batch_n=4, require_holdout=True)
    model, bundle, batches, _, cfg, test = C.load_run(run, cache, args, logging.getLogger('u_only'))
    assert cfg['beta_scope'] == model.beta_scope == 'u'
    assert cfg['u_prior'] == {'gaussian':'standard', 'dirichlet':'dirichlet', 'mog10':'learned_mog'}[row['prior']]
    assert model.u_prior_type == cfg['u_prior']
    assert len(batches) == 36
    records = []
    for batch, real, gen in C.prior_draws(model, bundle, batches, 500, test):
        records.append(dict(mode='prior', batch=batch,
            bc=energy_distance(real, gen, bray_curtis, 500, np.random.default_rng(7000 + batch)),
            richness_sq=float(((real > 0).sum(1).mean() - (gen > 0).sum(1).mean()) ** 2),
            **C.cov_terms(real, gen, True)))
    for batch, real, rep in C.posterior_draws(model, bundle, batches, 10, 300, test):
        records.append(dict(mode='posterior', batch=batch,
            bc=float((.5 * np.abs(rep - real[None]).sum(-1)).mean()),
            **C.cov_terms(real, rep.reshape(-1, rep.shape[-1]), False)))
    frame = pd.DataFrame(records)
    frame.to_csv(run / 'u_only_per_study.csv', index=False)
    prior = frame[frame['mode'] == 'prior']
    post = frame[frame['mode'] == 'posterior']
    history = pd.read_csv(run / 'training_history.csv')
    split = json.loads((run / 'holdout_split.json').read_text())
    result = dict(**row, beta_scope='u', validation_bc=val['bc'],
        validation_ids_sha1=val['validation_ids_sha1'], test_ids_sha1=split['test_ids_sha1'],
        bc=float(prior.bc.mean()), posterior_bc=float(post.bc.mean()),
        Fp=float(prior.offdiag.sum() / prior.real_offdiag_norm.sum()),
        posterior_Fp=float(post.offdiag.sum() / post.real_offdiag_norm.sum()),
        richness=float(np.sqrt(prior.richness_sq.mean())),
        epochs=len(history), fit_seconds=float(history.dt.sum()),
        checkpoint_sha256=weight_hash)
    assert all(np.isfinite(result[k]) for k in ['bc', 'posterior_bc', 'Fp', 'posterior_Fp', 'richness', 'validation_bc'])
    write_json(dest, result)
    print(json.dumps(result), flush=True)


def run_case(row):
    policy = OUT/'scope_policy.json'
    if policy.exists() and row['prior'] in json.loads(policy.read_text()).get('excluded_priors', []):
        print('Scope excluded:', row['prior'], row['run_dir'], flush=True)
        return
    emit(row)
    run = ROOT / row['run_dir']
    if not (run / 'best_model.pt').exists():
        subprocess.run([sys.executable, 'experiments/train_treevae.py', '--config', row['config']], cwd=ROOT, check=True)
    score(row)


def select():
    import statistics
    rows = json.loads((OUT / 'gaussian_plan.json').read_text())
    scores = [json.loads((ROOT / r['run_dir'] / 'u_only_validation.json').read_text()) for r in rows]
    by_seed = {}
    for row, value in zip(rows, scores):
        signature = value['validation_ids_sha1'], value['test_ids_sha1']
        assert by_seed.setdefault(row['seed'], signature) == signature
    means = {arm: statistics.mean(v['bc'] for r, v in zip(rows, scores) if r['arm'] == arm) for arm in SCHEDULES}
    chosen = min((arm for arm in SCHEDULES if arm != 'base'), key=lambda arm: (means[arm], arm))
    write_json(OUT / 'selection.json', dict(selected_arm=chosen, validation_mean_bc=means,
        improves_over_baseline=means[chosen] < means['base'], criterion='validation prior Bray-Curtis energy only'))
    transfers = [case(f, p, arm, seed) for f, p in GROUPS
                 for arm in ['base', chosen] for seed in range(3)]
    for row in transfers:
        emit(row)
    write_json(OUT / 'transfer_plan.json', transfers)
    print('Selected', chosen, means, flush=True)


def publish():
    import numpy as np
    import pandas as pd
    from scipy.stats import t
    plans = [json.loads((OUT / name).read_text()) for name in ['gaussian_plan.json', 'parallel_plan.json']]
    policy = json.loads((OUT/'scope_policy.json').read_text()) if (OUT/'scope_policy.json').exists() else {}
    excluded = policy.get('excluded_from_table', policy.get('excluded_priors', []))
    rows = [json.loads((ROOT / r['run_dir'] / 'u_only_metrics.json').read_text())
            for plan in plans for r in plan if r['prior'] not in excluded]
    frame = pd.DataFrame(rows)
    # All comparisons share sample IDs within seed, including across priors.
    for seed, group in frame.groupby('seed'):
        assert group.test_ids_sha1.nunique() == group.validation_ids_sha1.nunique() == 1
    frame.to_csv(OUT / 'per_seed.csv', index=False)
    selected = {}
    validation_ranking = {}
    active_priors = [p for p in ['gaussian', 'dirichlet', 'mog10'] if p not in excluded]
    for prior in active_priors:
        g = frame[(frame.family == 'ltn') & (frame.prior == prior)]
        means = g.groupby('arm').validation_bc.mean().to_dict()
        selected[prior] = min((arm for arm in SCHEDULES if arm != 'base'), key=lambda arm: (means[arm], arm))
        validation_ranking[prior] = means
    write_json(OUT/'selection.json', dict(selected_annealing_by_prior=selected,
        validation_mean_bc=validation_ranking, criterion='Validation prior Bray-Curtis energy only; independent per-prior ranking'))
    labels = {'base':r'$\beta=1$', 'b100_to1':r'$100\to1$',
              'b100_to10':r'$100\to10$', 'b1000_to10':r'$1000\to10$'}
    def cell(group, key, decimals):
        a = group[key].to_numpy(float)
        assert len(a) == 3
        return f'{a.mean():.{decimals}f}' + r' $\pm$ ' + f'{t.ppf(.975,2)*a.std(ddof=1)/np.sqrt(3):.{decimals}f}'
    lines = [r'\begin{table}[!ht]', r'\centering', r'\scriptsize',
        r'\setlength{\tabcolsep}{3pt}',
        r'\caption[KL weighting on $u$ only.]{LTN schedules with $\beta$ weighting only $\mathrm{KL}_u$, compared with DTM at $\beta=1$. Gaussian and Dirichlet priors are fixed; only MoG(10) is learned. Annealing holds 300 epochs, then decays over 100 epochs per decade. Test means $\pm$ 95\% CI, seeds 0--2.}',
        r'\label{tab:higher-beta}', r'\resizebox{\textwidth}{!}{%',
        r'\begin{tabular}{llrrr}', r'\toprule',
        r'Model / prior & Schedule & BC prior / posterior & $F_p$ prior & Richness RMSE \\', r'\midrule']
    reference = frame[frame.family == 'dtm']
    lines += [' & '.join(['DTM / Gaussian prior', labels['base'],
        cell(reference,'bc',4)+' / '+cell(reference,'posterior_bc',4),
        cell(reference,'Fp',3),cell(reference,'richness',2)]) + r' \\', r'\midrule']
    for prior, title in [('gaussian','Gaussian prior'), ('dirichlet','Dirichlet prior'), ('mog10','MoG(10)')]:
        if prior not in active_priors:
            continue
        for arm in SCHEDULES:
            g = frame[(frame.family == 'ltn') & (frame.prior == prior) & (frame.arm == arm)]
            schedule = labels[arm]
            lines.append(' & '.join(['LTN / '+title, schedule, cell(g,'bc',4)+' / '+cell(g,'posterior_bc',4), cell(g,'Fp',3), cell(g,'richness',2)]) + r' \\')
        lines.append(r'\addlinespace')
    lines += [r'\bottomrule', r'\end{tabular}', '}', r'\end{table}']
    table = '\n'.join(lines) + '\n'
    (OUT / 'higher_beta_results.tex').write_text(table)
    for directory in [ROOT/'overleaf_upload/thesis/thesis_assets', ROOT/'thesis/thesis_assets']:
        path = directory/'higher_beta_results.tex'
        before = OUT / ('before_upload.tex' if 'overleaf_upload' in str(directory) else 'before_companion.tex')
        if not before.exists(): shutil.copy2(path, before)
        path.write_text(table)
    frame[frame.family == 'dtm'].to_csv(OUT / 'dtm_baseline_per_seed.csv', index=False)
    summary = []
    for (family, prior, arm), g in frame.groupby(['family', 'prior', 'arm'], sort=False):
        summary.append(dict(family=family, prior=prior, arm=arm,
            **{key: cell(g, key, decimals) for key, decimals in
               [('bc',4), ('posterior_bc',4), ('Fp',3), ('posterior_Fp',3), ('richness',2)]}))
    pd.DataFrame(summary).to_csv(OUT / 'comparison_table.csv', index=False)
    rebuild()
    write_json(OUT / 'complete.json', dict(runs=len(frame), selected_annealing_by_prior=selected, table=str(OUT/'higher_beta_results.tex')))
    print('Published parallel prior sweeps with DTM beta=1 reference.', flush=True)


def rebuild():
    """Build current author source after the table update, without rewriting prose."""
    project = ROOT / 'overleaf_upload/thesis'
    build = OUT / 'build'
    build.mkdir(exist_ok=True)
    shutil.copy2(project/'thesis.bbl', build/'thesis.bbl')
    for i in range(7):
        compiled_source=(project/'thesis.tex').read_bytes()
        with (build/f'pass{i}.stdout').open('w') as stream:
            subprocess.run(['/software/texlive-2023/bin/x86_64-linux/pdflatex',
                '-interaction=nonstopmode', '-halt-on-error', '-recorder',
                '-output-directory='+str(build), 'thesis.tex'], cwd=project,
                stdout=stream, stderr=subprocess.STDOUT, check=True)
        log = (build/'thesis.log').read_text()
        if (project/'thesis.tex').read_bytes()!=compiled_source:
            continue
        if i >= 2 and not any(x in log for x in ['Label(s) may have changed', 'Rerun to get', 'Please rerun']):
            break
    assert not any(x in log for x in ['undefined references', 'undefined citations', 'LaTeX Error', 'Overfull'])
    for directory in [project, ROOT/'thesis']:
        shutil.copy2(build/'thesis.pdf', directory/'thesis.pdf')
    temp = build/'upload.tmp.zip'
    # Package compilation inputs, not analysis archives or the compiled thesis.
    # The recorder captures actual local figures and nested TeX dependencies.
    included = set(project.rglob('*.tex')) | set(project.rglob('*.bib'))
    if (project/'thesis.bbl').exists():
        included.add(project/'thesis.bbl')
    for line in (build/'thesis.fls').read_text().splitlines():
        if not line.startswith('INPUT '):
            continue
        path = Path(line[6:])
        path = (project/path).resolve() if not path.is_absolute() else path.resolve()
        try:
            path.relative_to(project)
        except ValueError:
            continue
        if path.is_file() and path != project/'thesis.pdf':
            included.add(path)
    with zipfile.ZipFile(temp, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(included):
            archive.write(path, path.relative_to(project))
    write_json(OUT/'upload_manifest.json', dict(
        policy='TeX sources, bibliography, and actual local compilation inputs',
        files=[str(path.relative_to(project)) for path in sorted(included)],
        compressed_bytes=temp.stat().st_size,
        uncompressed_bytes=sum(path.stat().st_size for path in included)))
    with zipfile.ZipFile(temp) as archive:
        assert archive.testzip() is None
        assert archive.read('thesis.tex')==compiled_source, 'Source changed during build; rebuild to include the latest author edit'
    assert (project/'thesis.tex').read_bytes()==compiled_source, 'Source changed during packaging; rebuild before publishing'
    assert temp.stat().st_size < 50_000_000
    temp.replace(ROOT/'thesis_updated_20261111.zip')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('phase', choices=['prepare', 'prepare_parallel', 'gaussian', 'parallel', 'select', 'transfer', 'publish', 'build'])
    ap.add_argument('--task', type=int, default=0)
    a = ap.parse_args()
    if a.phase == 'prepare': prepare()
    elif a.phase == 'prepare_parallel': prepare_parallel()
    elif a.phase == 'select': select()
    elif a.phase == 'publish': publish()
    elif a.phase == 'build': rebuild()
    else:
        plan = json.loads((OUT / (a.phase + '_plan.json')).read_text())
        run_case(plan[a.task])


if __name__ == '__main__': main()
