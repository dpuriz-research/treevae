# Local healthy age-12+ cMD stochastic batch-RE sweep

This is a matched 48-cell cMD counterpart of the HMC-QC random-effect block:
LTN / DTM / DM / LN x gate off/on x linear/xattn1/mhattn u-to-z mapping x
MLP/attention amortized latent batch-random-effect conditioner.

The established healthy age-12+ cMD cohort definition is used: healthy stool,
school-age/adult/senior, one sample per subject, studies with at least 50
qualifying samples, and taxa with prevalence at least 0.15. No top-N taxon
restriction is set, so all taxa passing this cohort-specific filter are used.

Run locally with:

```bash
bash experiments/run_cmd_age12plus_batchre_local.sh
```

The runner is resumable and skips any run with an existing `best_model.pt`.
