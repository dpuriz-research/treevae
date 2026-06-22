# Publishing this repo to GitHub

The repo is already organized for sharing: code is tracked, large data and outputs
are gitignored. Follow these steps.

## 1. Confirm what will be committed

```bash
git status                    # large dirs below should NOT appear
git check-ignore curatedMetagenomicData_output hmc_data outputs   # all 3 print = good
```

Tracked (committed): `src/`, `experiments/`, `configs/`, `dashboard/`, `assets/`,
top-level `README.md` / `CLAUDE.md` / `requirements.txt` / `Dockerfile`, docs.
Ignored (not committed): `curatedMetagenomicData_output/`, `hmc_data/`, `data/`,
`outputs/`, `archive/`, `*.pt` / `*.pth`, `*.log`.

## 2. Add a LICENSE (optional but expected for public repos)

Pick one at <https://choosealicense.com> (MIT is common for research code) and save
it as `LICENSE`.

## 3. Commit and push

```bash
git add -A
git commit -m "Add EDA dashboard; organize repo for sharing"

# Create the remote (needs the GitHub CLI: https://cli.github.com)
gh repo create treeratiovae --public --source=. --remote=origin --push
# …or manually:
#   git remote add origin git@github.com:<you>/treeratiovae.git
#   git push -u origin main
```

## 4. What collaborators do after cloning

```bash
git clone <repo-url> && cd <repo>
pip install -r dashboard/requirements.txt
# Obtain the datasets (not in the repo) and place them at:
#   curatedMetagenomicData_output/   hmc_data/
./dashboard/run_dashboard.sh
```

Because the datasets are gitignored, document where teammates fetch them (a shared
drive, S3/GCS bucket, or Hugging Face dataset) — or commit a small sampled subset
for a runnable demo. See `dashboard/DEPLOY.md`.

## Repo layout

```
src/treevae/      model + tree-ratio transform
src/dataset.py    cMD preprocessing
experiments/      training / generation / evaluation scripts
configs/treevae/  JSON run configs
dashboard/        Streamlit EDA app  (app.py, lib/, README.md, DEPLOY.md)
assets/           metaphlan3_tree.nwk (+ figures)
Dockerfile        containerised dashboard
```
