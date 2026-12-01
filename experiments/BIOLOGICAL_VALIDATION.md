# Biological validation experiments for the thesis deck

The slide draft is [`biological_validation_slides.tex`](../biological_validation_slides.tex). It is an insert for the main deck immediately before the appendix: add `\input{biological_validation_slides.tex}` at that point when ready. `presentation.tex` is unchanged. The frames describe planned experiments. Replace their claims with observed numbers only after inspecting the DSI outputs.

## Experiments

1. **Cross-study disease prediction.** [`evaluate_disease_loso.py`](evaluate_disease_loso.py) rebuilds the checkpoint's exact cMD cohort, extracts row-aligned raw CLR compositions and posterior-mean `u`/`z`, and fits a fixed-penalty logistic regression with one entire study held out at a time. CRC versus exactly healthy is primary at at least 20 samples per arm and study. IBD versus exactly healthy is exploratory at both 10 and 20 per arm. Cases are target-disease token matches without another IBD/CRC/T2D token. The script reports per-study AUROC, equal-study summaries, paired contrasts, and a training-label permutation control.
2. **Literature concordance.** [`evaluate_literature_taxa.py`](evaluate_literature_taxa.py) checks six prespecified species directions: IBD depletion of *Faecalibacterium prausnitzii* and *Roseburia intestinalis* and enrichment of *Escherichia coli*; CRC enrichment of *Fusobacterium nucleatum*, *Parvimonas micra*, and *Peptostreptococcus stomatis*. It reports fitted-marker availability and within-study case–healthy CLR differences from raw compositions and DTM decoder means evaluated at `z=u` (the study residual set to zero). Posterior draws quantify uncertainty in `u`, not uncertainty from participants or studies. Missing fitted species are marked unavailable, not counted as discordant.

The marker directions come from [Ning et al., *Nature Communications* 2023](https://www.nature.com/articles/s41467-023-42788-0) for IBD and [Yu et al., *Gut* 2017](https://doi.org/10.1136/gutjnl-2015-309800) for CRC. [Wirbel et al., *Nature Medicine* 2019](https://www.nature.com/articles/s41591-019-0406-6) supports cross-study CRC signature stability, while [Austin et al., *Nature Microbiology* 2025](https://www.nature.com/articles/s41564-025-01954-4) provides a leave-one-study-out prediction precedent. Some cMD studies overlap the published disease studies, so taxon direction agreement is literature concordance, not independent replication.

## Run on DSI

After manually syncing the source, submit from the DSI repository root:

```bash
cd ~/microbiome
sbatch experiments/biological_validation.sbatch
```

The two-array-task [`biological_validation.sbatch`](biological_validation.sbatch) runs both experiments. Its default checkpoint is `outputs/sec331_100k/disease_nonnewborn/disease_nonnewborn_dtm_uzmhattn/best_model.pt`, matching the fixed 100,000-read cMD results in the thesis. That checkpoint, the cMD abundance and metadata Parquet files, and `assets/metaphlan3_tree.nwk` must already exist on DSI. The script checks these inputs before work starts. `sync_to_dsi.sh` excludes `outputs/`, so syncing source alone does not upload a missing checkpoint.

To run against another existing checkpoint, for example the real-depth sensitivity run:

```bash
RUN_DIR=outputs/sec331/disease_nonnewborn/disease_nonnewborn_dtm_uzmhattn \
  sbatch experiments/biological_validation.sbatch
```

The jobs write `disease_loso/` and `literature_taxa/` under the selected run. After the default job finishes, pull the small CSV/JSON/PNG outputs with:

```bash
./sync_from_dsi.sh --root outputs/sec331_100k --cohort disease_nonnewborn \
  --only 'disease_nonnewborn_dtm_uzmhattn' --slim
```

Inspect `disease_loso/study_counts.csv`, `per_study_auroc.csv`, `summary.csv`, and `auroc_by_study.png`, then `literature_taxa/marker_availability.csv`, `study_effects.csv`, and `marker_summary.csv`. The JSON provenance/manifest files record the exact definitions. The 15% fitted-taxon prevalence filter may remove most CRC markers; if they are unavailable, a separately labeled lower-prevalence model is needed for that part of the literature test.

The pretrained VAE used unlabeled samples from every study and a study-conditioned encoder. The LOSO step holds out disease labels from the classifier; it is a transductive representation test, not a claim that the VAE can handle a never-seen study without adaptation.
