"""Deck EDA: sparsity, diversity, prevalence across cohorts -- from the real bundles."""
import json, sys, os
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path('/Users/dpuriz/genai')
sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(ROOT / 'experiments'))
from treevae.loader import load_bundle
import gen_configs as G

OUT = Path('/private/tmp/claude-501/-Users-dpuriz-Documents-genai/89730a1a-e5e2-41e4-af48-5a32ad0a1073/scratchpad/eda')
COHORTS = sys.argv[1].split(',')

def shannon(P):
    with np.errstate(divide='ignore', invalid='ignore'):
        L = np.where(P > 0, P * np.log(P), 0.0)
    return -L.sum(1)

def summarise(name, b):
    ds = b['dataset']
    X = ds.props.numpy()
    X = X / np.clip(X.sum(1, keepdims=True), 1e-12, None)
    N, K = X.shape
    pres = X > 0
    rich = pres.sum(1); prev = pres.mean(0); sh = shannon(X)
    bn = np.asarray(b['b_n'])
    rows = []
    for lev in np.unique(bn):
        m = bn == lev
        rows.append(dict(batch=int(lev), n=int(m.sum()),
                         richness=float(pres[m].sum(1).mean()),
                         shannon=float(sh[m].mean()),
                         zerofrac=float(1 - pres[m].mean()),
                         core50=int((pres[m].mean(0) >= 0.5).sum()),
                         top10_share=float(np.sort(X[m].mean(0))[::-1][:10].sum())))
    pb = pd.DataFrame(rows)
    s = dict(cohort=name, N=int(N), K=int(K), n_batches=int(len(np.unique(bn))),
             zero_frac=float(1 - pres.mean()),
             richness_mean=float(rich.mean()), richness_sd=float(rich.std()),
             richness_p05=float(np.percentile(rich,5)), richness_p95=float(np.percentile(rich,95)),
             shannon_mean=float(sh.mean()), shannon_sd=float(sh.std()),
             prev_median=float(np.median(prev)),
             taxa_prev_ge50=int((prev>=.5).sum()), taxa_prev_ge90=int((prev>=.9).sum()),
             top10_abund_share=float(np.sort(X.mean(0))[::-1][:10].sum()),
             top1_abund_share=float(np.sort(X.mean(0))[::-1][0]),
             perbatch_richness_cv=float(pb.richness.std()/pb.richness.mean()) if len(pb)>1 else 0.0,
             perbatch_richness_min=float(pb.richness.min()), perbatch_richness_max=float(pb.richness.max()),
             perbatch_shannon_min=float(pb.shannon.min()), perbatch_shannon_max=float(pb.shannon.max()),
             batch_n_min=int(pb.n.min()), batch_n_max=int(pb.n.max()), batch_n_median=float(pb.n.median()))
    pb.to_csv(OUT/f'perbatch_{name}.csv', index=False)
    np.save(OUT/f'prev_{name}.npy', prev); np.save(OUT/f'rich_{name}.npy', rich)
    np.save(OUT/f'shannon_{name}.npy', sh)
    if 'taxa' in b:
        pd.DataFrame(dict(taxon=list(b['taxa']), prev=prev,
                          mean_abund=X.mean(0))).to_csv(OUT/f'taxa_{name}.csv', index=False)
    return s

res = []
csv_out = OUT/f'cohort_eda_{COHORTS[0]}.csv'
for name in COHORTS:
    _tag, cfg = G.build(name, "dtm", "elbo")
    print('>>>', name, flush=True)
    try:
        b = load_bundle(cfg, ROOT)
        res.append(summarise(name, b))
        pd.DataFrame(res).to_csv(csv_out, index=False)
        print(json.dumps(res[-1], indent=1), flush=True)
    except Exception:
        import traceback; traceback.print_exc()
print('DONE')
