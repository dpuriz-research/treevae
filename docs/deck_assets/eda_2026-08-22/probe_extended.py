"""Extended model-free probe: batch-like vs biology-like covariates on raw CLR.

Continuous covariates (age, BMI) are binned into tertiles so every target is a
balanced k-class problem and chance is exactly 1/k.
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

def probe(Z, y, name, target, kind, rng, cap=8, min_per=40):
    y = pd.Series(y).fillna('NA').astype(str).values
    vc = pd.Series(y).value_counts()
    vc = vc[(vc >= min_per) & (~pd.Series(vc.index).isin(['NA','nan','unknown','']).values)]
    if len(vc) < 2: return None
    keep = list(vc.index[:cap]); per = int(min(vc[keep].min(), 300))
    idx = np.concatenate([rng.choice(np.where(y == c)[0], per, replace=False) for c in keep])
    Zs = StandardScaler().fit_transform(Z[idx]); ys = y[idx]
    accs = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(Zs, ys):
        m = LogisticRegression(max_iter=3000, C=1.0).fit(Zs[tr], ys[tr])
        accs.append(balanced_accuracy_score(ys[te], m.predict(Zs[te])))
    ch = 1/len(keep)
    return dict(cohort=name, target=target, kind=kind, k=len(keep), n_per_class=per,
                acc=float(np.mean(accs)), sd=float(np.std(accs)),
                chance=ch, ratio=float(np.mean(accs)/ch))

def tertiles(s):
    s = pd.to_numeric(s, errors='coerce')
    try:
        return pd.qcut(s, 3, labels=['low','mid','high']).astype(object).where(s.notna())
    except ValueError:
        return pd.Series(['NA']*len(s), index=s.index)

TARGETS = [
    ('study_name',          'batch (study)',        'technical', None),
    ('DNA_extraction_kit',  'DNA extraction kit',   'technical', None),
    ('sequencing_platform', 'sequencing platform',  'technical', None),
    ('country',             'country',              'population', None),
    ('non_westernized',     'non-westernised',      'population', None),
    ('age',                 'age (tertiles)',       'host', 'num'),
    ('BMI',                 'BMI (tertiles)',       'host', 'num'),
    ('age_category',        'age category',         'host', None),
    ('gender',              'host sex',             'host', None),
    ('antibiotics_current_use', 'antibiotics (current)', 'host', None),
]

rows = []
for name in sys.argv[1].split(','):
    _t, cfg = G.build(name, 'dtm', 'elbo')
    b = load_bundle(cfg, ROOT)
    Z = clr(b['dataset'].props.numpy()); md = b['metadata'].reset_index(drop=True)
    rng = np.random.default_rng(0)
    print('>>>', name, Z.shape, flush=True)
    for col, lab, kind, mode in TARGETS:
        if col not in md.columns:
            print('   skip (absent):', col); continue
        vals = tertiles(md[col]) if mode == 'num' else md[col]
        r = probe(Z, vals.values, name, lab, kind, rng)
        if r: rows.append(r); print('  ', json.dumps(r), flush=True)
        pd.DataFrame(rows).to_csv(OUT/'probe2.csv', index=False)
print('DONE')
