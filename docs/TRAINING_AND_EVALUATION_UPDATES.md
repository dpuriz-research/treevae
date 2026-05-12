# Training and Evaluation Updates (May 11, 2026)

## Summary

Updated `retrain_all.py` to train all 7 MrVI models with proper directory organization, and updated all evaluation scripts to handle both LTN-v1 and LTN-v2 variants.

---

## 1. retrain_all.py Changes

### Models Trained (7 total)

| Section | Model | Output Directory | Notes |
|---------|-------|------------------|-------|
| 1 | MrVI | `mrvi_output/` | Dirichlet-Multinomial |
| 2 | Hurdle-v2 | `mrvi_hurdle_v2_output/` | Hurdle gate + DM |
| 3 | Hurdle-v3 | `mrvi_hurdle_v3_output/` | Hurdle gate + UZ + DM |
| 4 | LTN-v1 | `mrvi_ltn_v1_output/` | Fixed covariance (Adam) |
| **4b** | **LTN-v2** | **`mrvi_ltn_v2_output/`** | **Sample-specific covariance (Adam-only)** |
| 5 | LTN-SGLD | `mrvi_ltn_sgld_output/` | SGLD posterior sampling on v1 |

### Key Changes

- **Section 4**: LTN-v1 training (fixed covariance)
  - Output: `mrvi_ltn_v1_output/` (was `mrvi_ltn_output/`)
  - Decoder: `decoder_version=1`

- **Section 4b (NEW)**: LTN-v2 training (sample-specific covariance)
  - Output: `mrvi_ltn_v2_output/`
  - Decoder: `decoder_version=2`
  - Adam-only training (no SGLD phase)

- **Section 5**: LTN-SGLD (SGLD ensemble on v1)
  - Output: `mrvi_ltn_sgld_output/` (was `mrvi_ltn_v2_output/`)
  - Decoder: `decoder_version=1` (fixed covariance required for SGLD)
  - Two-phase training: Adam warmup + SGLD sampling

### Running the Script

```bash
# Train all 7 models with default Gaussian prior
python retrain_all.py

# With MoG prior
python retrain_all.py --prior mog

# Skip SGLD phase (saves ~1–2 hours)
python retrain_all.py --skip-sgld

# Custom SGLD parameters
python retrain_all.py --sgld-lr 5e-6 --sgld-temp 0.3 --sgld-epochs 300
```

---

## 2. Evaluation Script Updates

### mmd_disease_eval.py

Updated to reference new directory structure:
- v1: `mrvi_ltn_v1_output/`
- v2: `mrvi_ltn_v2_output/`
- SGLD: `mrvi_ltn_sgld_output/`

Loads and evaluates all models when available.

### evaluate_generative_quality.py

Updated to:
- Load v1 from `mrvi_ltn_v1_output/`
- Load v2 from `mrvi_ltn_v2_output/` (when available)
- Load SGLD from `mrvi_ltn_sgld_output/` (when available)
- Generate samples from all three variants
- Include v2 and SGLD in plots and metrics

Model names in output:
- "LTN-v1" (was "MrVI-LTN")
- "LTN-v2" (new)
- "LTN-SGLD" (new)

### evaluate_all_models.py (NEW)

Combined evaluation script that:
- Evaluates all 7 models in a single run
- Computes generative quality metrics (Shannon entropy, richness, zero fraction, per-taxon mean)
- Computes MMD² distances in CLR space
- Generates unified output directory: `evaluate_all_output/<YYYY-MM-DD_HHMMSS>/`

Output files:
- `generative_quality_metrics.csv` — Diversity metrics for all models
- `generative_quality.png` — Quality visualizations
- `mmd_results.csv` — MMD² unconditional distances

Usage:
```bash
python evaluate_all_models.py --prior gaussian
python evaluate_all_models.py --prior mog
```

---

## 3. Directory Structure After Training

```
mrvi_output/
mrvi_hurdle_v2_output/
mrvi_hurdle_v3_output/
mrvi_ltn_v1_output/           (v1: fixed covariance)
mrvi_ltn_v2_output/           (v2: sample-specific covariance)
mrvi_ltn_sgld_output/         (SGLD ensemble on v1)
```

---

## 4. Compatibility Notes

- **LTN-v1 and LTN-v2 load from different directories** — evaluation scripts automatically detect which models are present
- **LTN-SGLD depends on v1 decoder** — requires decoder_version=1 for SGLD compatibility
- **All evaluation scripts gracefully skip missing models** — can run with any subset of trained models

---

## 5. Files Modified

| File | Changes |
|------|---------|
| `retrain_all.py` | Added section 4b for v2 training; renamed directories |
| `mmd_disease_eval.py` | Updated directory references and model loading |
| `evaluate_generative_quality.py` | Added v2 and SGLD support; updated plots/models |
| `evaluate_all_models.py` | New combined evaluation script |
| `DECODER_SWAP_AND_EVAL_UPDATES.md` | Existing documentation (still current) |

---

## Next Steps (Optional)

1. **Run training**: `python retrain_all.py --prior gaussian` (takes ~6–8 hours with SGLD)
2. **Run combined evaluation**: `python evaluate_all_models.py` (generates all metrics in one output directory)
3. **Update slides**: Include results from both v1 and v2 LTN models
