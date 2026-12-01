# cMD rebuild — 2026-08-17 cohort change, + architecture-sweep coverage fix

Every cMD run predating this is **not comparable** and has been deleted locally.

**HMC results are untouched.** Verified still present: `outputs/gold/hmc_qc/`
(1.3G, 33 runs, 33 metrics.json, 33 best_model.pt) and
`outputs/treevae_master_zoo/hmc_full/` (369M). `sync_to_dsi.sh` excludes
`outputs/` entirely and `sync_from_dsi.sh` has no `--delete`, so no step here can
remove an HMC result. `rerun_hmc_arch` (below) DOES submit new HMC jobs, but it
only adds cells — it does not touch or invalidate the existing hmc_qc results.

## FIRST: fix the two stuck zoo chunks

If `squeue` shows array tasks pending with reason `(PartitionTimeLimit)`, the
requested 12h walltime (`gold.sbatch`'s `--time` default) doesn't fit before an
upcoming reservation. Cancel only the PENDING range (cancelling the bare job id
also kills its RUNNING tasks) and resubmit with a shorter, still-generous window
— nothing in this whole rebuild has ever taken longer than 309 min (5.2h):

```bash
scancel 1393733_[44-119]
scancel 1393830
sbatch --time=06:00:00 --array=44-119%24  --export=ALL,CFGDIR=configs/treevae/rerun_cmd_zoo experiments/gold.sbatch
sbatch --time=06:00:00 --array=120-167%24 --export=ALL,CFGDIR=configs/treevae/rerun_cmd_zoo experiments/gold.sbatch
```

## What changed in the cohort (rerun_cmd_{gold,best,zoo,arch})

Three linked cohort-definition changes, all in `CMD_DATA` (`experiments/gen_configs.py`)
and the pipeline order in `src/dataset.py`:

| | before | after |
|---|---|---|
| study-size floor | none (`min_study_participants=0`) | **≥50 participants**, measured on the modelled cohort |
| non-i.i.d. handling | off; sweeps used a **seeded random** sample per subject | **on by default**, taking the **chronologically first** sample (`days_from_first_collection`) |
| filter order | taxa selected on the full stool table (`after_prevalence`) | **`before_prevalence`** — disease/age filter first, then ≥50, then the 15% prevalence taxa filter |

Pipeline is now: **stool → disease/age → chronological dedup → ≥50 participants → 15% prevalence**.

Measured on `disease_nonnewborn`: N 14,704 → **10,348**, batches 74 → **47**, K 130 → **142**
(taxa selection now sees the phenotype cohort, so more taxa clear 15% within it).
1,261 of 1,321 multi-sample subjects resolve chronologically; 60 fall back to the
seeded random pick because no row carries a date (mostly `HMP_2012`).
`combined4` has no disease/age row filter, so filter *order* doesn't change it,
but it still gains the ≥50 floor and chronological dedup, so its `arch` cells are
part of this invalidation too — hence `rerun_cmd_arch` below.

## NEW: architecture-sweep coverage gap (rerun_cmd_arch, rerun_hmc_arch)

Audited every function in `gen_configs.py` that compares `uz_type` (the
FiLM/linear/mlp/attention/xattn1/mhattn choice for the u→z residual) across more
than one value. There are exactly two: `arch_matrix()` and
`xattn_variant_matrix()`, and **both were `combined4`-only**. Every HMC cell
anywhere else in the file (`hmc_qc_matrix`, `hmc_qc_mrvi_matrix`,
`hmc_qc_ln_matrix`, and the core `matrix()` for `hmc_denovo`) never passes `uz=`,
so it silently takes `build()`'s hardcoded per-model default (`mhattn` for
`dm_tree`, else `xattn1`) — a single fixed choice, never a compared set. The
architecture question had never been tested at any HMC batch count.

Fixed by generalizing `ARCH_COHORT` (singular) to `ARCH_COHORTS = ("combined4",
"hmc_qc")` in `arch_matrix()`. `hmc_qc` was chosen over `hmc_denovo` because it's
the QC'd, currently-scored focus cohort (213 batches — the large-batch stress
test). Verified in both directions: the 48 `hmc_qc_arch_*` configs carry
`loader=hmc` and NONE of the new cMD keys (`min_study_participants`,
`one_per_subject`); the 48 `combined4_arch_*` configs carry the new cMD cohort
settings and no HMC keys. `hmc_qc`'s own cohort definition (QC filters,
`min_study_samples=100`) is completely unchanged by anything in this rebuild —
this is new coverage, not an invalidation of existing hmc_qc results.

## Config sets and array sizing

`sync_to_dsi.sh` rsyncs **without `--delete`**, so stale remote configs are never
removed on their own. Regenerated cMD configs carry a new `_iid_` infix, so
pushing into the existing `configs/treevae/{gold,zoo,best}` would leave the
remote holding BOTH generations — and `gold.sbatch` globs + sorts that
directory, so a bare `--array` would run a scrambled mixture. Every set below
therefore lives under a name the remote has never seen.

| set | configs | cohort(s) | notes |
|---|---|---|---|
| `rerun_cmd_gold` | 61 | 7 cMD cohorts | |
| `rerun_cmd_best` | 21 | 7 cMD cohorts | |
| `rerun_cmd_zoo`  | 168 | 7 cMD cohorts | split into 2+ chunks — see QOS below |
| `rerun_cmd_arch` | 48 | combined4 | 4 models × 6 uz_type × {elbo,elbo_mrvi} |
| `rerun_hmc_arch` | 48 | hmc_qc | same sweep, new coverage — not a rerun |

All cMD sets verified 0 HMC configs leaked and correct filter keys; both HMC-touching
paths verified 0 cMD keys leaked.

**DO NOT delete `configs/treevae/{gold,zoo,best,sweep_arch}` on the remote.**
They still hold valid HMC configs (11 + 48 in gold/zoo). The rerun sets use
directory names the remote has never seen, so stale configs there cannot affect
these jobs. The one footgun: `sbatch experiments/gold.sbatch` **without**
`CFGDIR` defaults to `configs/treevae/gold`, which now holds both generations —
always pass `CFGDIR` explicitly.

### QOS is the binding constraint, not `%N`

Measured this run: `general` QOS = **200 submitted / 24 running** per user
(`sacctmgr show qos`). `%N` only throttles concurrency within one array; it does
nothing about the 200 submit cap, which is shared across every array you have in
flight. Submit in chunks and check `squeue -u $USER -h -r | wc -l` before adding
more — leave margin (submitting to exactly 200 will bounce anything else queued).

## Submit

```bash
# 1. push code + configs (from the repo root)
./sync_to_dsi.sh

# 2. on the cluster
ssh dpurizhansky@login.ds.uchicago.edu
cd ~/microbiome

# 3. submit. gold.sbatch reads CFGDIR; CLI --array overrides its directive.
#    Chunk sizes below assume nothing else of yours is queued; check
#    `squeue -u $USER -h -r | wc -l` and adjust so submitted+running stays under 200.
sbatch --array=0-60%24  --export=ALL,CFGDIR=configs/treevae/rerun_cmd_gold experiments/gold.sbatch
sbatch --array=0-20%24  --export=ALL,CFGDIR=configs/treevae/rerun_cmd_best experiments/gold.sbatch
sbatch --array=0-47%24  --export=ALL,CFGDIR=configs/treevae/rerun_cmd_arch experiments/gold.sbatch
sbatch --array=0-47%24  --export=ALL,CFGDIR=configs/treevae/rerun_hmc_arch experiments/gold.sbatch

# zoo (168) — submit in chunks that fit under the 200 submit cap alongside the above:
sbatch --array=0-99%24   --export=ALL,CFGDIR=configs/treevae/rerun_cmd_zoo experiments/gold.sbatch
# once squeue count has dropped:
sbatch --array=100-167%24 --export=ALL,CFGDIR=configs/treevae/rerun_cmd_zoo experiments/gold.sbatch
```

If the node python lacks torch, add `PY=$HOME/miniconda3/envs/genai/bin/python` to
the `--export` list — `gold.sbatch` searches `$HOME` conda envs first for exactly
this reason.

### Time estimates (from `dsi_logs/` historical per-cohort×model timings)

| set | serial CPU | wall @ 24 concurrent |
|---|---|---|
| gold + best (82 tasks) | ~6.6h | ~20–90 min (dtmm sets the tail: median 89 min, worst 309 min) |
| zoo (168 tasks) | ~10h | ~1–2.5h (ltn_pg/ln_pg on disease_nonnewborn: ~60–75 min each) |
| rerun_cmd_arch (48, combined4) | ~1–2h | a few minutes — combined4 cells run ~1–2 min each historically |
| rerun_hmc_arch (48, hmc_qc) | ~13.5h (median-based) | ~35–70 min — hmc_qc per-cell cost is 16–40 min (213 batches vs combined4's 4), this is the new set's real cost |

## Pull back

```bash
./sync_from_dsi.sh              # or --no-ckpt for metrics/CSVs only
```

No `--delete`, so it will not disturb the local `outputs/gold/hmc_qc/` being kept.

## Then, locally

```bash
PY=/Users/dpuriz/Applications/miniconda3/envs/genai/bin/python
for c in configs/treevae/rerun_cmd_zoo/*.json  configs/treevae/rerun_cmd_gold/*.json \
         configs/treevae/rerun_cmd_best/*.json configs/treevae/rerun_cmd_arch/*.json \
         configs/treevae/rerun_hmc_arch/*.json; do
  $PY experiments/score_one.py --config $c
done
$PY experiments/scoreboard.py --set all

$PY docs/plot_eda.py && $PY docs/plot_eval_measures.py && $PY docs/plot_tree_effect.py \
  && $PY docs/plot_loss_mode.py && $PY docs/plot_diversity_calibration.py \
  && $PY docs/plot_batch_disease_signal.py
$PY docs/build_thesis_presentation.py
```

The deck's hardcoded cross-cohort table and the tree-ablation slides read numbers
that will all move — refresh them against the new `metrics.json` before the deck
is shown. Figures regenerate from live metrics automatically; the hardcoded
tables do not. The architecture-sweep results (new: hmc_qc arm) don't yet have a
deck slide at all — add one once both `rerun_cmd_arch` and `rerun_hmc_arch` are
scored, so combined4 and hmc_qc can be shown side by side.
