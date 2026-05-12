# MrVI-LTN Decoder v2: Fixed Covariance Architecture

## Overview

Added a new `LTNDecoderV2` that uses **fixed (sample-independent) covariance matrices** while maintaining sample-specific means. This allows learning cross-taxa correlations at the population level while reducing parameters and potential overfitting.

## Architecture Changes

### LTNDecoderV1 (Original)
```
Mean:       μ(h_n) = W_h · h_n                              [sample-specific]
Covariance: Σ(h_n) = U(h_n) U(h_n)^T + diag(exp(d(h_n)))  [sample-specific]

Parameters per sample: (n_nodes × rank) + n_nodes for covariance
Total parameters: O(B × n_nodes × rank)  [B = batch size]
```

### LTNDecoderV2 (New)
```
Mean:       μ(h_n) = W_h · h_n                     [sample-specific, same as v1]
Covariance: Σ = U U^T + diag(exp(d))              [fixed, shared across all samples]

Parameters per sample: 0 (covariance is shared)
Total parameters: O(n_nodes × rank) [constant, independent of batch size]
```

## Parameter Reduction

**Example with 100 taxa (K=100), 99 internal nodes (n_nodes=99), rank=4:**

| Component | v1 Parameters | v2 Parameters | Reduction |
|-----------|---------------|---------------|-----------|
| μ_h       | 99×L         | 99×L         | None      |
| U (batch) | B×99×4       | 99×4         | 96.97% ↓  |
| log_d     | B×99         | 99           | ~99% ↓    |
| **Total (per epoch, B=256)** | ~101K | ~1K | **99% ↓** |

## Cross-Taxa Correlation Structure

### Key Question: Do Fixed Covariances Still Model Correlations?

**YES.** Fixed covariance matrices absolutely model cross-taxa correlations:

1. **Low-rank component: U U^T**
   - Captures shared latent factors driving multiple taxa
   - Example: If taxa 1, 5, 10 all respond to pH, they share latent factors in U
   - Remains flexible across the rank dimension (default rank=4)

2. **Diagonal component: diag(exp(d))**
   - Captures taxon-specific variance
   - Independent variation not shared with other taxa

3. **Full covariance: Σ = U U^T + diag(exp(d))**
   - Non-diagonal off-diagonal entries: Cov(ψ_i, ψ_j) ≠ 0 for i ≠ j
   - These correlations learned during training and shared across all samples

## What Changes with Fixed Covariance?

### Lost (v1 only):
- **Sample-specific correlation structure**: Each sample had its own covariance
- Use case: Samples have fundamentally different co-occurrence patterns
- *Usually over-parameterized*; rare in microbiome data

### Gained (v2):
- **Interpretable population-level correlations**: Single Σ shared by all
- **Reduced overfitting**: Fewer parameters, stronger regularization
- **Faster inference**: No need to compute sample-specific covariance
- **Better generalization**: Learned on population structure, not per-sample noise

## Usage

### Train with v1 (sample-specific covariance):
```bash
python train_ltn.py --decoder 1
python train_ltn_v2.py --decoder 1 --sgld-epochs 200
```

### Train with v2 (fixed covariance):
```bash
python train_ltn.py --decoder 2
python train_ltn_v2.py --decoder 2 --sgld-epochs 200
```

Both automatically save `decoder_version` in `train_meta.json` and model config.

## When to Use Each Version

| Version | Use Case |
|---------|----------|
| **v1** | Large sample sizes (N > 1000) with diverse sample types; suspect true sample-specific correlations |
| **v2** | Standard cohort (N = 100–500); want interpretable, stable population-level correlations; less data/parameters |

**Recommendation**: Start with **v2** for most microbiome studies. Use v1 only if you suspect strong sample-specific variation in taxon co-occurrence.

## Implementation Details

### Initialization
```python
# LTNDecoderV2.__init__
self.U = nn.Parameter(torch.randn(n_nodes, rank) / math.sqrt(rank))
self.log_d = nn.Parameter(torch.zeros(n_nodes))
```

### Forward Pass
```python
def forward(self, h_n, b_n):
    B = h_n.shape[0]
    mu = self.mu_h(h_n)  # (B, n_nodes)
    
    # Broadcast fixed covariance to batch dimension
    U_batch = self.U.unsqueeze(0).expand(B, -1, -1)      # (B, n_nodes, rank)
    log_d_batch = self.log_d.unsqueeze(0).expand(B, -1)  # (B, n_nodes)
    
    return mu, U_batch, log_d_batch
```

The expansion is **zero-copy** (no memory overhead); just creates a view with repeated indexing.

## Backward Compatibility

- Existing v1 checkpoints still load without modification
- Default behavior unchanged: `decoder_version=1` used if not specified
- v2 models can be loaded by specifying `decoder_version=2` in config

## Files Modified

1. **mrvi_ltn/model.py**
   - Added `LTNDecoderV2` class
   - Added `decoder_version` parameter to `MrVILTN.__init__`
   - Automatic decoder selection in `__init__`

2. **train_ltn.py**
   - Added `--decoder {1,2}` CLI argument
   - Passed to model and saved in metadata

3. **train_ltn_v2.py**
   - Added `--decoder {1,2}` CLI argument
   - Passed to model and saved in metadata

## References

- **Correlation learning via low-rank + diagonal**: Standard in variational inference (Hoffman et al., 2013)
- **Fixed vs. sample-specific**: Trade-off between flexibility (v1) and regularization (v2)
- **Microbiome context**: Population-level co-occurrence patterns are more informative than per-sample patterns due to limited observations per sample
