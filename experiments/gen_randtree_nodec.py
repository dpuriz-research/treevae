#!/usr/bin/env python
"""Extend the existing paired tree-label control to nonneural LTN decoding."""
import csv,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'src'))
from treevae.loader import bundle_signature
EXPECTED={'combined4':149,'combined10':139,'disease_nonnewborn':143,'healthy_nonnewborn':136}
rows=[]
for original in csv.DictReader((ROOT/'experiments/randtree_runs.tsv').open(),delimiter='\t'):
    cfg=json.loads((ROOT/original['config']).read_text());cohort=cfg['out_dir'].split('/')[-2]
    arm=cfg['_randtree']['arm'];seed=int(original['seed']);name=f'{cohort}_ltn_nonneural_{arm}'
    cfg.update(decoder='none',latent_dim=EXPECTED[cohort],out_dir=f'outputs/randtree_nodec/s{seed}/{cohort}/{name}')
    cfg['_randtree'].update(cohort=cohort,decoder='nonneural',neural_reference=original['run_dir'],effective_latent_dim=EXPECTED[cohort])
    cfg['_comment']='Nonneural extension of matched LTN phylogeny / shuffled-tip control; original study map, covariance, standard prior and 100k counts retained.'
    path=ROOT/f'configs/treevae/randtree_nodec/cmd/s{seed}__{name}.json';path.parent.mkdir(parents=True,exist_ok=True)
    text=json.dumps(cfg,indent=2)+'\n'
    if path.exists():assert path.read_text()==text,path
    else:path.write_text(text)
    rows.append(dict(run_dir=cfg['out_dir'],bundle=hashlib.sha1(bundle_signature(cfg).encode()).hexdigest()[:10],config=str(path.relative_to(ROOT)),tags='randtree_nodec',seed=seed,source_run_dir=f'outputs/randtree_nodec/{cohort}/{name}',arm=f'{cohort}/{arm}'))
assert len(rows)==40
with (ROOT/'experiments/randtree_nodec_runs.tsv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
print('40 nonneural fits: 4 cMD cohorts × 5 seeds × phylogenetic/shuffled labels; existing neural control retained.')
