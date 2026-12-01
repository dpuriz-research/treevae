"""Author-requested TODO mode for identified AI additions, never original prose."""
from pathlib import Path
import json,re

ROOT=Path(__file__).resolve().parent.parent
ASSETS=ROOT/'overleaf_upload/thesis/thesis_assets'
MODE=ROOT/'outputs/thesis_supplements/data/editorial_mode.json'

def enabled():
    return MODE.exists() and json.loads(MODE.read_text()).get('ai_prose')=='todos'

def clean_caption(text,filename):
    if not enabled():return text
    name=Path(filename).name
    if name=='new_noz_mini.tex':
        legend=r'Within-study $F$: prior / posterior; pooled prior $F$; $n=3$ seeds; ---: not applicable.'
    else:
        modes='Prior only' if name in ['new_randtree.tex','new_randtree_nodec.tex','new_healthy_factorial.tex','new_healthy_sampling.tex','new_ltn_matched_depth.tex','new_covariance_nodec.tex'] else 'Prior / posterior'
        legend=(r'BC; richness MSE (taxa$^2$); richness RMSE (taxa); '
                r'covariance $F$; CLR-MMD$^2$. '+modes+r'; five seeds; ---: pending.')
    context=''
    if name=='new_healthy_unconditional.tex':
        context=r'36 studies, 7,433 samples; 100k reads. Learned-prior LTN: GL $\lambda=1$; latent 16 / 136 (neural / nonneural). '
    if name=='new_healthy_factorial.tex':context='Full 36-study healthy cohort; common learned Gaussian prior family; 100k reads. PLN--Tree nonneural arms: N/A. '
    if name=='new_healthy_sampling.tex':context='Same conditioned neural checkpoints; latent variation retained; output noise off, then output/count noise off. '
    if name=='new_nodec.tex':context='Three healthy studies and their pool; seven dataset/map settings. '
    if name=='new_healthy_single.tex':context='36 healthy studies, each fit alone on 137 shared taxa; no study map; means over studies. '
    if name=='new_randtree_nodec.tex':context='Study map retained; standard prior; 100k reads. '
    if name=='new_covariance_nodec.tex':
        context='LifeLinesDeep; fixed output links, no study map; learned diagonal Gaussian prior; observed depths. References: covariance only. '
        legend=legend.replace('five seeds','three seeds')
    pattern=r'\\caption\[([^\]]+)\]\{.*?\}(\\label\{[^}]+\})'
    def replace(m):
        return r'\caption['+m[1]+']{'+m[1]+' '+context+legend+'}'+m[2]
    updated,n=re.subn(pattern,replace,text,count=1,flags=re.S)
    assert n==1,filename
    return updated
