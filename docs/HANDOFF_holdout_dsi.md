# Handoff: held-out evaluation, state as of 2026-10-29

Read `CLAUDE.md` first, especially "Held-out evaluation (`holdout`, added
2026-10-22)". This note covers what has happened since, what is still open,
and the rules for working on DSI. Repo root on DSI: `~/microbiome`.

## What the project is doing right now

The thesis (`thesis.tex`, chapter 3) compares six likelihood families (DM,
DTM, LN, LTN, PLN, PLN-Tree) and several other design choices for a
batch-conditioned VAE on microbiome compositions:
- batch map
- output covariance
- root count / depth
- rarefaction
- tail temperature
- loss
- prior
- amortization

Until 2026-10-21 every table score was in-sample. The current phase replaces
them with held-out scores:
- a 70/30 split stratified by study;
- 5 replicate seeds per cell;
- scoring on test rows only;
- tables showing the mean over the 5 seeds.

## Where it stands

**Training:** all 4,250 held-out configs (850 cells × 5 seeds) are done. Six
runs timed out at the default walltime and were rerun with longer limits.

**Scoring:** 4,249 of the 4,250 runs have test scores in all three files
(`metrics_{paper,cov,mmd}_test.json`). Each of the four tail-temperature arms
is complete at 575 runs: T in {0.3, 0.5} × c in {0.001, 0.01}, 115 cells × 5
seeds.

**Missing:** one run has no score:
`outputs/holdout/s0/sec331_latent/hmc_qc/hmc_qc_ltn_vamp`. Because of it,
that cell has no 5-seed mean (849/850 cells have one), and the HMC LTN
VampPrior cell in the prior table is blank.

**Laptop side, done 2026-10-29:**
- Pulled scores with `./sync_from_dsi.sh --root outputs/holdout --scores-only`.
- Rebuilt the averages: `holdout_aggregate.py`.
- Rendered the held-out tables with
  `render_current_ch3_tables.py --holdout`, which writes
  `thesis_assets/holdout/` (31 files).
- Set `\holdouttrue` in `thesis.tex`. It compiles cleanly.

**Thesis files:**
- `thesis.tex` is the current version. It has the held-out switch (now on)
  and the held-out protocol paragraph.
- `thesis2.tex` is the user's older copy:
  - in-sample tables;
  - "perfect-generator floor" wording instead of `F_{\mathrm{ref}}`;
  - no switch.
- Both files have the updated abstract (no table or section references) and
  acknowledgments.

## What the held-out results say

From `experiments/holdout_consistency.py`, read-only, output in
`outputs/holdout/_aggregate/seed_consistency.csv`.

**Between likelihood families: robust.** 95-99.9% of score variance comes
from the family, not the seed. Family rankings are nearly identical across
seeds (Kendall's W 0.98).

**Abstract claims: all hold on held-out data.**
- Tree beats flat (DTM>DM, LTN>LN, PLN-Tree>PLN) in 15/15 cohort pairs, every
  gap beyond seed noise.
- An attention batch map is best in 28/30 family × cohort cells and within
  seed noise of the best in 30/30.
- LN and PLN overestimate richness. Richness RMSE is 35-89 and 64-85 taxa,
  against DM/DTM's 2.5-5; real samples average 47-65 taxa. LTN and PLN-Tree
  overestimate too, less.
- Tail temperature cuts LN/LTN/PLN/PLN-Tree richness error to 7-23 taxa with
  negligible Bray-Curtis cost.

**PLN-Tree vs DTM on cMD: often within seed noise.** All 9 family-level
disagreements with the in-sample tables are swaps between these two.

**Choices within a family: mostly seed noise.** This covers conditioner,
covariance, loss, prior and amortization picks: 95 of 150 are close calls.
For example, the loss table's pick wins in only 48% of seeds. The bold "best
setting" cells there should be read as "no detectable difference". Root
depth, rarefaction and heteroscedastic covariance are settled (winner holds in
90-95% of seeds).

**Covariance distance (off-diagonal Frobenius) separates families but barely
separates arms within a family.** Only 12% of its within-family variance is
the arm.

## Open items, roughly in priority order

1. **The missing run.** Find out whether
   `s0/sec331_latent/hmc_qc/hmc_qc_ltn_vamp` trained:
   - does `best_model.pt` exist?
   - what does `./experiments/py.sh experiments/holdout_status.py --list failed,timeout,oom,died` report?

   If it is untrained, retrain with
   `ONLY=hmc TIME_HMC=10:00:00 nohup ./experiments/holdout_submit.sh train > holdout_submit5.log 2>&1 &`.
   Then run `./experiments/holdout_submit.sh score`. Scoring skips finished
   runs and re-aggregates.
2. **The PLN validation-loss flag (unresolved).** `holdout_status.py` flags
   about 151 PLN / PLN-Tree runs whose best val loss is about 1.6× the source
   (in-sample) run's. The usual band is 0.67-1.5×; the median ratio over all
   runs is 1.006. Candidate causes:
   - early stopping on a slow, noisy plateau: the fit sees ~60% of the data,
     so there are fewer steps per epoch; patience is 60, the epoch cap 600
     for cMD and 150 for HMC;
   - a change to `src/treevae/pln.py` after the source runs: pln.py was
     modified Sep 30, the source runs date from Sep 24, and the file is
     untracked in git;
   - a val-loss normalisation difference (sum vs mean over val rows).

   To diagnose, compare `training_history.csv` of flagged runs against their
   source runs: first-epoch val, epochs run, best epoch. Check whether the
   held-out PLN scores look off relative to the in-sample ones. They do not
   look broken in the tables: PLN-Tree is still one of the best families.
3. **Appendix follow-up grids are still in-sample.** These are the full
   loss/prior/amortization grids in `thesis_assets/sec331_followup_bc.tex`
   and `_cov.tex`, rendered by `experiments/render_score_tables.py`, which has
   no held-out mode and asserts on in-sample run counts. The thesis protocol
   paragraph says every score in the chapter is held-out. Either add a
   held-out mode or relabel those captions as in-sample. Ask the user which
   they prefer.
4. **One stale sentence in thesis.tex.** The covariance-fidelity paragraph's
   "rank correlation 0.77-0.99" was computed on in-sample scores.
5. **Possible wording change** in the thesis: soften within-family "best
   setting" claims, given item 3 of the results section above. Ask the user
   first.

## Rules for working on DSI

- **Python:** there is no `python` on the login node PATH. Use
  `./experiments/py.sh <script>`, adding `REQUIRE='torch, pandas, sklearn'`
  when needed.
- **Heavy work goes through SLURM.** Use `sbatch` for training, scoring and
  bundle loads; never run them on the login node. Read-only checkers
  (`holdout_status.py`, `holdout_consistency.py`) are fine on the login node.
- **Never overwrite existing runs.** Held-out runs live under
  `outputs/holdout/s<seed>/...`; source runs under `outputs/sec331*` must not
  be touched.
- **Scoring is test-only by construction.** There is no flag that scores a
  held-out run in-sample, and none should be added.
- **No double-submitting training.** Do not rerun `holdout_submit.sh train`
  while hold* tasks for the same loader are queued: the script refuses unless
  `FORCE=1`. `ONLY=cmd|hmc` restricts the pass and its check to one loader,
  so one pass per loader can run side by side. `score` can run alongside
  training: runs without `best_model.pt` are skipped as "not trained yet".
- **SLURM limits:**
  - array indices must stay below MaxArraySize, so the feeder uses
    `CFGLIST` + `IDX_OFFSET`;
  - the home quota has filled before. Check `df -h ~` and `quota -s` before
    anything that writes a lot.
- **File syncing:** the user's laptop pushes source with `./sync_to_dsi.sh`,
  which rsyncs everything except `outputs/`, `logs/`, `archive/` and `.git/`.
  **Any edit made to source files on DSI is overwritten by the laptop's next
  push**, so tell the user exactly which files you changed so they can copy
  them back. `outputs/` is never pushed from the laptop, so DSI's results are
  safe from that.
- **Git:** do not commit unless asked.
- **Thesis tables:** the tables in `thesis_assets/holdout/` were rendered on
  the laptop. If you re-render on DSI, the user has to pull `thesis_assets/`
  back.

## Useful commands (from `~/microbiome`)

```bash
./experiments/py.sh experiments/holdout_status.py              # every cell's training state + flags
./experiments/py.sh experiments/holdout_status.py --list suspect
./experiments/py.sh experiments/holdout_consistency.py         # seed agreement report
./experiments/py.sh experiments/holdout_aggregate.py           # 5-seed means -> outputs/holdout/_mean
./experiments/holdout_submit.sh score                          # (re)score; skips finished runs
squeue -u $USER
```
