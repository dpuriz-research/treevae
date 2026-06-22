# TreeRatioVAE

A generative model for microbiome relative-abundance data that uses the **MetaPhlAn3
phylogenetic tree** and the **tree-ratio transform** to generate realistic synthetic
samples **conditioned on study/sequencing batch**.

It combines two ideas:
- the **tree-ratio transform** — binomial log-odds splits down the phylogenetic tree
  (Logistic-Tree Normal, [arXiv 2106.15051](https://arxiv.org/abs/2106.15051)) — as the
  likelihood, and
- an amortized **VAE with FiLM batch conditioning** and VAMP sampling for augmentation
  (TaxaPLN, [arXiv 2507.03588](https://arxiv.org/abs/2507.03588)).

> The previous six-model research project is preserved under `archive/` (gitignored).

## How it works

```
rel. abundance ─(stool + taxa∈tree + prevalence≥15%)→ 125 taxa ─Multinomial(100k)→ counts
                                                                          │
   MetaPhlAn3 tree → prune → strictly binary (124 interior nodes)        │
                                                                          ▼
                       tree-ratio transform: ψ̂ = per-node log-odds   ◄────┘
                                   │
   encoder q(z | ψ̂, batch) → z → decoder p(ψ | z, batch) → binomial likelihood
                                   │
   generate(batch): z ~ prior/VAMP → ψ → inverse transform → relative abundances
```

## Project structure
```
src/treevae/        # the model
  tree.py           # tree-ratio transform + synonym reconciliation + count sampler
  data.py           # build_dataset(): data + tree pipeline
  model.py          # TreeRatioVAE (FiLM encoder/decoder, ELBO, generate)
src/dataset.py      # load_and_preprocess() (stool + prevalence filtering)
src/components.py   # shared NN blocks (MLP, FiLM)
experiments/
  train_treevae.py     # training entrypoint
  generate_treevae.py  # batch-conditional generation + eval (MMD², Bray–Curtis, PCoA)
configs/treevae/    # JSON configs
dashboard/          # local Streamlit EDA dashboard (see dashboard/README.md)
assets/metaphlan3_tree.nwk          # MetaPhlAn3 phylogenetic tree
curatedMetagenomicData_output/      # raw data tables (gitignored — do not delete)
hmc_data/                           # Human Microbiome Compendium (gitignored)
```

## EDA dashboard
An interactive Streamlit dashboard for exploring both data sources (cMD + HMC),
viewing the phylogenetic/taxonomic trees, importing training curves & evaluation
plots by batch, and running Bray–Curtis PCoA:
```bash
pip install -r dashboard/requirements.txt
./dashboard/run_dashboard.sh          # → http://localhost:8501
```
See [dashboard/README.md](dashboard/README.md) for sections and
[dashboard/DEPLOY.md](dashboard/DEPLOY.md) for remote hosting.

## Quick start
```bash
pip install -r requirements.txt

# Train
python experiments/train_treevae.py --config configs/treevae/default.json

# Generate per-batch synthetic samples + sanity eval
python experiments/generate_treevae.py --run outputs/treevae/default --mode vamp
```

Scripts self-configure `sys.path`, so no `PYTHONPATH` prefix is needed.

## Data
N≈20,784 stool samples from `curatedMetagenomicData`, **K=125 taxa** by default:
taxa are first restricted to those reachable in the MetaPhlAn3 tree (exact match or
synonym-recovered rename), then the most common are kept via a prevalence threshold
(`min_prevalence`, default 0.15 — change it in the config), across 85 study batches.
See [CLAUDE.md](CLAUDE.md) for full model and training details.
