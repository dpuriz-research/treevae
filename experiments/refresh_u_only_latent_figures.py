"""Refresh the affected thesis latent figures from the completed u-only fits."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT/'outputs/u_only_beta_20261111/latent_figures'
SOURCE = ROOT/'outputs/u_only_beta_20261111'
ASSETS = ROOT/'overleaf_upload/thesis/thesis_assets'


def run(family, prior, arm):
    return f'outputs/u_only_beta_20261111/runs/{family}_{prior}_{arm}_s0'


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    selection = json.loads((SOURCE/'selection.json').read_text())['selected_annealing_by_prior']
    dtm = run('dtm','gaussian','base')
    gaussian = run('ltn','gaussian','base')
    cases = [dict(stem='latent_uz_posterior_vs_prior',
        models=[('DTM',dtm),('LTN',gaussian)],
        title='Healthy cohort (36 studies): fixed isotropic Gaussian, beta = 1'),
        dict(stem='latent_uz_prior_dirichlet',
        models=[('LTN Gaussian',gaussian),('LTN Dirichlet',run('ltn','dirichlet','base'))],
        title='Healthy cohort (36 studies): LTN, fixed Gaussian versus fixed Dirichlet, beta = 1'),
        dict(stem='latent_uz_prior_mog',
        models=[('LTN Gaussian',gaussian),('LTN MoG(10)',run('ltn','mog10','base'))],
        title='Healthy cohort (36 studies): LTN, fixed Gaussian versus learned MoG(10), beta = 1')]
    for prior, title in [('gaussian','fixed isotropic Gaussian'),('dirichlet','fixed Dirichlet'),('mog10','learned MoG(10)')]:
        arm = selection[prior]
        schedule = arm.removeprefix('b').replace('_to',' to ')
        models = ([('DTM beta=1',dtm),('LTN annealed',run('ltn',prior,arm))]
                  if prior == 'gaussian' else
                  [('LTN beta=1',run('ltn',prior,'base')),('LTN annealed',run('ltn',prior,arm))])
        cases.append(dict(stem='latent_uz_beta_'+prior,models=models,
            title=f'Healthy cohort (36 studies): {title}; LTN beta {schedule} (u KL only)'))
    tasks = []
    for case in cases:
        for split in ['test','train']:
            tasks.append(dict(**case,split=split,
                output_stem=case['stem']+('_training' if split=='train' else '')))
    for task in tasks:
        for _, directory in task['models']:
            assert (ROOT/directory/'best_model.pt').exists(),directory
    (OUT/'plan.json').write_text(json.dumps(tasks,indent=2)+'\n')
    print('Prepared',len(tasks),'figures from completed checkpoints.',flush=True)


def render(index):
    task=json.loads((OUT/'plan.json').read_text())[index]
    subprocess.run([sys.executable,'experiments/plot_latent_posterior_vs_prior.py',
        '--models',';'.join(label+'::'+directory for label,directory in task['models']),
        '--out-dir',str(OUT/'renders'),'--stem',task['output_stem'],
        '--posterior-split',task['split'],'--title',task['title']],cwd=ROOT,check=True)


def replace_caption(path, label, body):
    from research_document_policy import caption_spans
    text=path.read_text()
    marker=text.index(r'\label{'+label+'}')
    candidates=[span for span in caption_spans(text) if span[0]<marker]
    start,end,short,_=candidates[-1]
    text=text[:start]+r'\caption'+('['+short+']' if short else '')+'{'+body+'}'+text[end:]
    path.write_text(text)


def publish():
    sys.path.insert(0,str(ROOT/'experiments'))
    tasks=json.loads((OUT/'plan.json').read_text())
    # Validate every figure before replacing any thesis asset.
    audit=[]
    for task in tasks:
        source=OUT/'renders'/(task['output_stem']+'_s0.json')
        meta=json.loads(source.read_text())
        assert meta['n_training_plotted']==(4425 if task['split']=='train' else 0)
        assert meta['n_test_plotted']==(2228 if task['split']=='test' else 0)
        assert meta['n_validation_excluded']==780
        for model,(_,directory) in zip(meta['models'],task['models']):
            checkpoint=ROOT/directory/'best_model.pt'
            assert model['checkpoint_sha256']==hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            assert model['config']['beta_scope']=='u'
            assert model['u_prior'] in ['standard','dirichlet','learned_mog']
        audit.append(dict(stem=task['output_stem'],split=task['split'],models=meta['models'],
            n_training_plotted=meta['n_training_plotted'],n_test_plotted=meta['n_test_plotted']))
    before=OUT/'before'
    before.mkdir(exist_ok=True)
    for task in tasks:
        stem=task['output_stem']
        for suffix in ['.pdf','.png','.json','.csv']:
            target=ASSETS/(stem+suffix)
            if target.exists() and not (before/target.name).exists():shutil.copy2(target,before/target.name)
            shutil.copy2(OUT/'renders'/(stem+'_s0'+suffix),target)
            shutil.copy2(target,ROOT/'thesis/thesis_assets'/target.name)
    caption_files=['latent_prior_figures.tex','latent_beta_figures.tex','latent_beta_figures_appendix.tex']
    for name in caption_files:
        if not (before/name).exists():shutil.copy2(ASSETS/name,before/name)
    source=ROOT/'overleaf_upload/thesis/thesis.tex'
    if not (before/'thesis.tex').exists():shutil.copy2(source,before/'thesis.tex')
    replace_caption(source,'fig:latent-uz',r'Held-out posterior draws and prior contours for DTM and LTN, with fixed isotropic Gaussian priors and $\beta=1$. Contours enclose 50\% (solid) and 90\% (dashed) of prior draws.')
    replace_caption(ASSETS/'latent_prior_figures.tex','fig:latent-uz-prior-dirichlet',r'Held-out posterior draws and prior contours for LTN at $\beta=1$: fixed isotropic Gaussian versus fixed Dirichlet priors (16 latent coordinates).')
    replace_caption(ASSETS/'latent_prior_figures.tex','fig:latent-uz-prior-mog',r'Held-out posterior draws and prior contours for LTN at $\beta=1$: a fixed isotropic Gaussian versus a learned 10-component Gaussian-mixture prior.')
    selection=json.loads((SOURCE/'selection.json').read_text())['selected_annealing_by_prior']
    schedule=lambda p: '$'+selection[p].removeprefix('b').replace('_to',r'\to')+'$'
    replace_caption(ASSETS/'latent_beta_figures.tex','fig:latent-uz-beta-gaussian',r'Held-out posterior draws and prior contours with fixed isotropic Gaussian priors: DTM at $\beta=1$, LTN annealed '+schedule('gaussian')+r', with $\beta$ weighting only $\mathrm{KL}_u$ (\Cref{tab:higher-beta}). Hold: 300 epochs; decay: 100 epochs per decade.')
    for prior,name in [('mog10','learned 10-component Gaussian-mixture'),('dirichlet','fixed Dirichlet')]:
        replace_caption(ASSETS/'latent_beta_figures_appendix.tex','fig:latent-uz-beta-'+prior,
            r'Held-out posterior draws and prior contours for LTN with a '+name+r' prior: constant $\beta=1$ versus annealing '+schedule(prior)+r', with $\beta$ weighting only $\mathrm{KL}_u$. The annealed schedule minimizes validation prior Bray--Curtis among the three annealing settings (\Cref{tab:higher-beta}). Hold: 300 epochs; decay: 100 epochs per decade.')
    for name in caption_files:shutil.copy2(ASSETS/name,ROOT/'thesis/thesis_assets'/name)
    shutil.copy2(source,ROOT/'thesis/thesis.tex')
    (OUT/'provenance.json').write_text(json.dumps(audit,indent=2)+'\n')
    from u_only_beta import rebuild
    rebuild()
    (OUT/'complete.json').write_text(json.dumps(dict(figures=len(tasks),selection=selection,
        changes='Affected baseline/prior/annealing figures and their training-only counterparts; captions identify current checkpoint settings; Section 3.3.2 unchanged'),indent=2)+'\n')
    print('Published',len(tasks),'checkpoint-verified figures and rebuilt thesis.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=['prepare','render','publish'])
    parser.add_argument('--task',type=int,default=0)
    args=parser.parse_args()
    if args.phase=='prepare':prepare()
    elif args.phase=='render':render(args.task)
    else:publish()
