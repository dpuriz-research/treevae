"""Model-free signal probe: how strongly does batch vs biology read out of RAW CLR?

Balanced-accuracy of a multinomial logistic regression, 5-fold CV, on a
class-balanced subsample so 'chance' = 1/n_classes exactly.
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

ROOT = Path('/Users/dpuriz/genai')
sys.path.insert(0, str(ROOT/'src')); sys.path.insert(0, str(ROOT/'experiments'))
from treevae.loader import load_bundle
import gen_configs as G
OUT = Path('/private/tmp/claude-501/-Users-dpuriz-Documents-genai/89730a1a-e5e2-41e4-af48-5a32ad0a1073/scratchpad/eda')

def clr(X):
    X = X / np.clip(X.sum(1, keepdims=True), 1e-12, None)
    Z = np.log(X + 1e-6)
    return Z - Z.mean(1, keepdims=True)

def probe(Z, y, name, target, rng, n_classes_cap=8, min_per=40):
    y = pd.Series(y).fillna('NA').astype(str).values
    vc = pd.Series(y).value_counts()
    vc = vc[(vc >= min_per) & (~pd.Series(vc.index).isin(['NA','nan','unknown','']).values)]
    if len(vc) < 2: return None
    keep = list(vc.index[:n_classes_cap])
    per = int(min(vc[keep].min(), 300))
    idx = []
    for c in keep:
        ci = np.where(y == c)[0]; idx.append(rng.choice(ci, per, replace=False))
    idx = np.concatenate(idx); Zs, ys = Z[idx], y[idx]
    Zs = StandardScaler().fit_transform(Zs)
    accs = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(Zs, ys):
        m = LogisticRegression(max_iter=2000, C=1.0)
        m.fit(Zs[tr], ys[tr])
        accs.append(balanced_accuracy_score(ys[te], m.predict(Zs[te])))
    ch = 1/len(keep)
    return dict(cohort=name, target=target, k=len(keep), n_per_class=per,
                acc=float(np.mean(accs)), sd=float(np.std(accs)),
                chance=ch, ratio=float(np.mean(accs)/ch))

TARGETS = {
 'cmd': [('study_name','batch (study)'), ('disease','disease'), ('country','country'),
         ('age_category','age category'), ('gender','sex'),
         ('sequencing_platform','platform'), ('DNA_extraction_kit','extraction kit'),
         ('non_westernized','westernisation')],
 'hmc': [('project','batch (project)'), ('region','world region'),
         ('instrument','instrument'), ('iso','country (ISO)')],
}
rows = []
for name in sys.argv[1].split(','):
    _t, cfg = G.build(name, 'dtm', 'elbo')
    b = load_bundle(cfg, ROOT)
    Z = clr(b['dataset'].props.numpy()); md = b['metadata'].reset_index(drop=True)
    kind = 'hmc' if cfg.get('loader') == 'hmc' else 'cmd'
    rng = np.random.default_rng(0)
    print('>>>', name, Z.shape, flush=True)
    for col, lab in TARGETS[kind]:
        if col not in md.columns: print('   skip', col); continue
        r = probe(Z, md[col].values, name, lab, rng)
        if r: rows.append(r); print('  ', json.dumps(r), flush=True)
        pd.DataFrame(rows).to_csv(OUT/f'probe_{sys.argv[1].split(",")[0]}.csv', index=False)
print('DONE')
