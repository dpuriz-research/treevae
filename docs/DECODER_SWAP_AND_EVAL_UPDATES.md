# LTN Decoder Swap & Evaluation Script Updates (May 11, 2026)

## Summary of Changes

This document summarizes the redesignation of LTN decoder versions and updates to evaluation scripts.

---

## 1. LTN Decoder Version Swap

### Rationale
The original v2 (fixed covariance) is simpler and more suitable for SGLD posterior sampling. The original v1 (sample-specific covariance) is more flexible but riskier for overfitting. We swapped designations to align with this intuition.

### New Designations

**Decoder v1 (Fixed Population Covariance) — RECOMMENDED**
```
μ(h_n) = W_h · h_n                    [sample-specific mean]
Σ = U U^T + diag(exp(d))              [fixed, shared across samples]
```
- **Parameters:** (n_nodes × rank) + n_nodes (shared)
- **Use with:** Adam training AND SGLD posterior sampling
- **Pros:** Simpler, fewer parameters, numerically stable, regularized
- **Cons:** Assumes homogeneous covariance structure across samples
- **Default:** Both `train_ltn.py` and `retrain_all.py`

**Decoder v2 (Sample-Specific Covariance) — FLEXIBLE**
```
μ(h_n) = W_h · h_n                    [sample-specific mean]
Σ(h_n) = U(h_n)U(h_n)^T + diag(exp(d(h_n)))  [sample-specific, flexible]
```
- **Parameters:** B × [(n_nodes × rank) + n_nodes] (per-sample)
- **Use with:** Adam training ONLY (no SGLD)
- **Pros:** Flexible, can adapt covariance per sample/disease
- **Cons:** Higher capacity → overfitting risk, incompatible with SGLD
- **Usage:** `python train_ltn.py --decoder 2`

### Constraint: SGLD Compatibility

**train_ltn_v2.py now validates:**
```python
if args.decoder != 1:
    print("ERROR: SGLD posterior sampling requires --decoder 1 (fixed covariance)")
    exit(1)
```

Attempting to train LTN-SGLD with `--decoder 2` will fail with a clear error message.

---

## 2. Model Files Updated

### mrvi_ltn/model.py
- Renamed original `LTNDecoder` → `LTNDecoderV1` (now has fixed covariance)
- Renamed original `LTNDecoderV2` → `LTNDecoderV2Original`, then replaced with new class definition
- `MrVILTN.__init__` now accepts `decoder_version` parameter (1 or 2)
- Automatic decoder selection based on version

### train_ltn.py
- Added `--decoder {1, 2}` CLI argument (default: 1)
- Updated help text: "1=fixed covariance (use with SGLD), 2=sample-specific (Adam only)"
- Saves `decoder_version` in model config and metadata

### train_ltn_v2.py
- Added `--decoder {1, 2}` CLI argument (default: 1)
- **Added validation:** exits if `--decoder != 1`
- Saves `decoder_version` in model config and metadata

---

## 3. Evaluation Scripts Updated

### retrain_all.py
- Updated docstring to explain v1 vs v2 designations
- MrVI-LTN training now uses `decoder_version=1` (fixed covariance)
- LTN-SGLD training now uses `decoder_version=1` (fixed covariance)
- Both model configs save `decoder_version` field

**Usage (unchanged):**
```bash
python retrain_all.py --prior gaussian
python retrain_all.py --skip-sgld
```

### mmd_disease_eval.py
- Updated docstring header
- Added note: "LTN uses decoder_version=1 (fixed population covariance)"
- No functional changes (reads pre-computed outputs)

### evaluate_generative_quality.py
- Updated docstring header
- Added note: "LTN uses decoder_version=1 (fixed population covariance)"
- Added: "All hurdle models use Multinomial draws + renormalization"
- No functional changes (reads pre-computed outputs)

---

## 4. Cross-Taxa Correlation Modeling

### Does v1 (Fixed Covariance) Still Model Correlations?

**YES.** The fixed covariance absolutely models cross-taxa correlations:

1. **Low-rank component: U U^T**
   - Captures shared latent factors (e.g., inflammatory response affecting multiple taxa)
   - Remains flexible via the rank dimension (rank=4 default)

2. **Off-diagonal structure: Cov(ψ_i, ψ_j) ≠ 0**
   - Non-zero covariances learned from data during Adam phase
   - Shared across all samples (population-level correlation structure)

3. **Diagonal component: diag(exp(d))**
   - Taxon-specific variance independent of other taxa

**Trade-off:** v1 assumes correlation structure is the same for all samples. This is reasonable in microbiome studies where general co-occurrence patterns are stable across individuals but mean abundances vary with disease/batch.

---

## 5. Backward Compatibility

- Existing v1 checkpoints (with original meaning) can still be loaded with `decoder_version=1` in new code, but they implement the **new v1 definition** (fixed covariance)
- If you have old checkpoints, they must be retrained with the correct decoder_version designation
- Default behavior: `decoder_version=1` is used if not specified

---

## 6. Summary Table

| Component | v1 (Fixed Cov) | v2 (Sample-Specific Cov) |
|-----------|----------------|--------------------------|
| Mean | W_h · h_n | W_h · h_n |
| Covariance | Shared Σ | Σ(h_n) per sample |
| Parameters | O(n_nodes × rank) | O(B × n_nodes × rank) |
| Cross-taxa correlations | ✓ (population-level) | ✓ (per-sample) |
| SGLD compatible | ✓ | ✗ |
| Training method | Adam or Adam+SGLD | Adam only |
| Overfitting risk | Low | Higher |
| Recommended for | Standard cohorts | If high sample diversity expected |

---

## 7. Running the Updated Code

### Train MrVI-LTN with default v1 (fixed covariance):
```bash
python train_ltn.py --prior gaussian
```

### Train MrVI-LTN with v2 (sample-specific, Adam-only):
```bash
python train_ltn.py --decoder 2 --prior gaussian
```

### Train LTN-SGLD (only v1 works):
```bash
python train_ltn_v2.py --prior gaussian  # Uses --decoder 1 by default
```

### Train everything:
```bash
python retrain_all.py --prior gaussian
# Uses v1 for both LTN and LTN-SGLD automatically
```

---

## 8. Files Modified Summary

| File | Changes |
|------|---------|
| `mrvi_ltn/model.py` | Renamed classes, added `decoder_version` parameter |
| `train_ltn.py` | Added `--decoder` arg, updated help |
| `train_ltn_v2.py` | Added `--decoder` arg + SGLD validation |
| `retrain_all.py` | Updated docs, specifies `decoder_version=1` for both LTN models |
| `mmd_disease_eval.py` | Updated docs header |
| `evaluate_generative_quality.py` | Updated docs header |
| `models_overview.pdf` | Slide deck updated with correct v1/v2 definitions |

---

## 9. Testing the Implementation

To verify the changes work correctly:

```bash
# Should succeed (v1 is default and compatible with SGLD)
python train_ltn_v2.py --sgld-epochs 10 --warmup 10

# Should fail with clear error (v2 not compatible with SGLD)
python train_ltn_v2.py --decoder 2 --sgld-epochs 10

# Should succeed (v2 with Adam only)
python train_ltn.py --decoder 2 --prior gaussian
```

---

## Notes

- All Hurdle models (v1, v2, v3) continue to use Dirichlet-Multinomial likelihood with proper numerical stability
- Both Encoder ($q(u_n)$) and latent structure ($z_n$) are unchanged
- Only decoder covariance modeling differs between v1 and v2
- Population-level correlations are still learned and shared in v1, just at the population level rather than per-sample
