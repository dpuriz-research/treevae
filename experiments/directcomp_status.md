# Direct composition experiment, 2026-11-07

## 100k threshold extension

Both detdec and directcomp manifests now include hard-threshold scoring at
10, 100, and 1000 expected reads with N=100000: T=0 and cutoffs 0.0001,
0.001, and 0.01. Values below the cutoff are zeroed and compositions are
renormalized. The unthresholded baseline remains available. No retraining.
The detdec generator emits these tags; the directcomp generator inherits them.

Submitted directcomp threshold arrays: 62554104, 62554106, 62554127;
aggregate 62554129. Submitted detdec threshold arrays: 62554134, 62554136,
62554138; aggregate 62554140. Baseline passes skip existing scores.
Threshold results carry `_test_T0_c<cutoff>`; aggregate summaries carry
the corresponding `_T0_c<cutoff>` suffix.

Completed: all 1890 threshold score files (2 arms x 3 thresholds x 105 runs
x 3 metric suites). Each file was verified to use test data, T=0, and the
specified cutoff. All six threshold summaries cover 21 cells with five
seeds and all three metric suites.

All 105 detdec training tasks in array 62552288 completed successfully.
`gen_cmd_directcomp.py` prepares evaluation copies in `outputs/directcomp/`
with `gen_direct_compositions=true`. These reuse the exact trained weights,
embedded holdout split, and holdout sidecar from `outputs/detdec/`.
The source checkpoints and their count-sampled generation remain available.

Both arms map the Gaussian latent through the neural decoder, with zero
output residual. The directcomp arm returns the resulting composition
(scaled by depth for the scorer interface) without a count draw. Training
still uses the original count likelihood. This does not introduce a new
composition regression objective. Positive outputs generally imply richness K.

Validation: `tests/test_nodec.py` passed, including deterministic residual
and direct-composition generation for LN, LTN, and PLN. All 105 copied
checkpoints were checked for tensor-identical weights and identical holdout
sidecars.

Scoring submitted:

- directcomp: array 62552495, collect 62552496, aggregate 62552497.
- detdec (count-sampled comparison): array 62552506, collect 62552507,
  aggregate 62552508.

Both arms have completed all 315 test score files each (paper, covariance,
and MMD for 105 runs). Both aggregates are complete: 21/21 cells with five
seeds for every metric family, producing 63 mean files per arm. All score
files were checked for `eval_split=test`, and summary rows for five seeds.
The detdec aggregate was also run locally after its collect job completed,
while the scheduler aggregate was waiting for priority.
Results are under `outputs/{directcomp,detdec}/_aggregate/`, with seed
means under `_mean/`.

To prepare again after changing source checkpoints:

```bash
python experiments/gen_cmd_directcomp.py --check
python experiments/gen_cmd_directcomp.py
SWEEP=directcomp ./experiments/sweep_submit.sh score
```

Regeneration replaces evaluation checkpoints. If sources change, existing
scores must be recomputed explicitly with `EXTRA=--overwrite`.
