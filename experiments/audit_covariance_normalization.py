"""Recover exact five-seed Fp summaries and audit their legacy table matches.

Never normalize a rounded table entry. Match raw mean/CI to per-seed source
scores within its cohort/model/mode, and retain a full provenance registry.
"""
from pathlib import Path
from collections import defaultdict, Counter
import csv
import json
import re
import statistics
import sys

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'experiments'))
from research_document_policy import cells
from table_captions import _group_end
OUT=ROOT/'outputs/covariance_consistency_20261111'
COHORTS={'cMD--4':'combined4','cMD--10':'combined10','Disease':'disease_nonnewborn','Healthy':'healthy_nonnewborn','HMC':'hmc_qc'}
FAMILIES={'DM':'dm','DTM':'dtm','LN':'ln','LTN':'ltn','PLN':'pln','PLN--Tree':'plntree'}


def sources():
    grouped=defaultdict(dict)
    paths=Path('/tmp/all_cov_json_20261111.txt').read_text().splitlines()
    # Include temperature controls alongside each base source.
    paths+=Path('/tmp/thesis_cov_sources_20261111.txt').read_text().splitlines()
    for name in set(paths):
        m=re.match(r'outputs/(thesis_rcc_restore|holdout|decoder_refit)/s([0-4])/(.+)',name)
        if m and m[3].startswith(('sec331','combined','healthy','disease','hmc')):
            grouped[(m[1],m[3])][int(m[2])]=ROOT/name
    registry=[]
    for (origin,name),files in grouped.items():
        if set(files)!={0,1,2,3,4}:continue
        data=[json.loads(files[i].read_text()) for i in range(5)]
        if not all(d.get('eval_split')=='test' for d in data):continue
        cohort=next((c for c in COHORTS.values() if c+'/' in name),None)
        family=re.search(r'_(dm|dtm|ln|ltn|pln|plntree)(?:_|/)',name)
        if not cohort or not family:continue
        for mode,prefix in [('prior','gen'),('posterior','gt')]:
            for floor in [False,True] if mode=='prior' else [False]:
                rawkey=prefix+'_cov_offdiag'+('_floor' if floor else '')
                normkey=rawkey+'_normalized'
                values=[];raw=[]
                for seed,d in enumerate(data):
                    per=files[seed].with_name(files[seed].name.replace('metrics_cov','metrics_cov_per_batch').replace('.json','.csv'))
                    if not per.exists():break
                    rows=[r for r in csv.DictReader(per.open()) if r['mode']==mode]
                    if not rows:break
                    n=sum(float(r['real_offdiag_norm']) for r in rows)
                    key='offdiag_floor' if floor else 'offdiag'
                    if not all(r.get(key) for r in rows) or n<=0:break
                    raw.append(sum(float(r[key]) for r in rows)/len(rows))
                    values.append(sum(float(r[key]) for r in rows)/n)
                    assert abs(raw[-1]-d[rawkey])<1e-10,(per,rawkey)
                    if normkey in d:assert abs(values[-1]-d[normkey])<1e-10,(per,normkey)
                if len(values)!=5:continue
                registry.append(dict(origin=origin,source=name,files=[str(files[i].relative_to(ROOT)) for i in range(5)],cohort=cohort,family=family[1],mode=mode,floor=floor,
                    raw_mean=statistics.mean(raw),raw_ci=2.7764451051977987*statistics.stdev(raw)/5**.5,
                    mean=statistics.mean(values),ci=2.7764451051977987*statistics.stdev(values)/5**.5,per_seed=values))
    return registry


def audit(registry):
    records=[]
    for path in (ROOT/'overleaf_upload/thesis/thesis_assets/holdout').glob('sec331*.tex'):
        text=path.read_text()
        if 'Raw' not in text or r'\pcov{' not in text:continue
        headers=[];section_cohort=None
        for lineno,line in enumerate(text.splitlines(),1):
            row=cells(line)
            if row[0] in ['Model','Likelihood']:
                headers=[COHORTS[c.strip().removesuffix(r'\\').strip()] for c in row if c.strip().removesuffix(r'\\').strip() in COHORTS]
            if r'\rowcolor' in line:
                for title,cohort in COHORTS.items():
                    if r'\textit{'+title+'}' in line:section_cohort=cohort
            if r'\pcov{' not in line:continue
            family=FAMILIES.get(row[0]);floor=row[0].startswith('$D_')
            if not family and not floor:continue
            last=len(row)-1
            for col,cell in enumerate(row):
                matches=list(re.finditer(r'\\pcov\{',cell))
                if not matches:continue
                cohort=headers[col-(len(row)-len(headers))] if headers and col>=len(row)-len(headers) else section_cohort
                for pos,m in enumerate(matches):
                    end=_group_end(cell,m.end()-1);body=cell[m.end():end-1]
                    numbers=re.findall(r'-?\d+\.\d+',body)
                    if not numbers:continue
                    mode='prior' if pos%2==0 else 'posterior'
                    found=[r for r in registry if r['cohort']==cohort and (floor or r['family']==family) and r['mode']==mode and r['floor']==floor and f'{r["raw_mean"]:.4f}'==numbers[0] and (len(numbers)<2 or f'{r["raw_ci"]:.4f}'==numbers[1])]
                    signatures={(f'{r["mean"]:.4f}',f'{r["ci"]:.4f}') for r in found}
                    status='verified' if len(signatures)==1 else 'ambiguous' if found else 'missing'
                    records.append(dict(file=path.name,line=lineno,column=col,position=pos,cohort=cohort,family=family,mode=mode,floor=floor,original=body,status=status,candidates=found))
    return records


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    registry=sources();(OUT/'normalization_registry.json').write_text(json.dumps(registry,indent=2)+'\n')
    records=audit(registry);(OUT/'legacy_cell_audit.json').write_text(json.dumps(records,indent=2)+'\n')
    print('Exact per-seed source summaries:',len(registry))
    for name in sorted({r['file'] for r in records}):
        print(name,dict(Counter(r['status'] for r in records if r['file']==name)))
