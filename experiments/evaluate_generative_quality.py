"""
evaluate_generative_quality.py
Posterior predictive check: do generated samples match real microbiome data?

Models compared
---------------
  MrVI        — Dirichlet-Multinomial, no hurdle
  Hurdle-v2   — hurdle gate + Dirichlet-Multinomial
  Hurdle-v3   — hurdle gate + lightweight UZ + Dirichlet-Multinomial
  LTN-v1      — Logistic-Tree Normal (decoder v1: fixed covariance)
  LTN-v2      — Logistic-Tree Normal (decoder v2: sample-specific covariance)
  LTN-SGLD    — Logistic-Tree Normal with SGLD posterior sampling

Note: All hurdle models use Multinomial draws + renormalization.
      LTN uses updated directory structure: mrvi_ltn_v1_output, mrvi_ltn_v2_output, mrvi_ltn_sgld_output

Metrics (all on the shared taxa subset)
----------------------------------------
  Shannon entropy   — KDE + KS test vs real
  Observed richness — KDE + KS test
  Zero fraction     — KDE + KS test
  Per-taxon mean    — Pearson r, RMSE (log scale)
  Bray-Curtis ECDF  — real–real vs real–generated vs generated–generated

Outputs
-------
  compare_output/<YYYY-MM-DD_HHMMSS>/generative_quality.png
"""

import sys, warnings, importlib, argparse, json
warnings.filterwarnings("ignore")

from datetime import datetime
from pathlib import Path

_ap = argparse.ArgumentParser()
_ap.add_argument("--prior", choices=["gaussian","mog"], default=None)
_ARGS = _ap.parse_args()

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from scipy.stats import ks_2samp, pearsonr, entropy as scipy_entropy
from scipy.special import expit as sigmoid
from scipy.stats import gaussian_kde

sys.path.insert(0, ".")

RUN_TS  = datetime.now().strftime("%Y-%m-%d_%H%M%S")
OUT_DIR = Path("compare_output") / RUN_TS
OUT_DIR.mkdir(parents=True, exist_ok=True)
print(f"Output directory: {OUT_DIR}")

RNG     = np.random.default_rng(42)
N_GEN   = 3000
BATCH   = 512
N_READS = 10_000   # multinomial sequencing-depth simulation for all models

# ═══════════════════════════════════════════════════════════════════════════════
# 1. Shared taxa alignment
# ═══════════════════════════════════════════════════════════════════════════════

taxa_mrvi = pd.read_csv("mrvi_output/feature_taxa.csv")["taxon"].tolist()
taxa_ltn  = open("mrvi_ltn_v1_output/taxa_used.txt").read().splitlines()
SHARED    = [t for t in taxa_mrvi if t in set(taxa_ltn)]
K         = len(SHARED)
print(f"Shared taxa: {K}")

# ═══════════════════════════════════════════════════════════════════════════════
# 2. Load real data & saved inference outputs
# ═══════════════════════════════════════════════════════════════════════════════

from dataset import load_and_preprocess
from mrvi_ltn.tree import get_tree_taxa

_tree_universe = get_tree_taxa("metaphlan_tree.nwk")
pp    = load_and_preprocess("curatedMetagenomicData_output", top_n=100, rand_n=0,
                             taxa_universe=_tree_universe)
meta  = pp["metadata"]
abund = (pd.read_parquet("curatedMetagenomicData_output/relative_abundance.parquet")
           .set_index("sample_id")
           .loc[meta.index])

z_mrvi   = pd.read_parquet("mrvi_output/z_latents.parquet").set_index("sample_id")
z_h2     = pd.read_parquet("mrvi_hurdle_v2_output/z_latents.parquet").set_index("sample_id")
z_h3     = pd.read_parquet("mrvi_hurdle_v3_output/z_latents.parquet").set_index("sample_id")
z_ltn    = pd.read_parquet("mrvi_ltn_v1_output/z_latents.parquet")
psi_all  = pd.read_parquet("mrvi_ltn_v1_output/psi_means.parquet")
_z_ltn2  = (pd.read_parquet("mrvi_ltn_v2_output/z_latents.parquet")
            if Path("mrvi_ltn_v2_output/z_latents.parquet").exists() else None)
_z_ltn_sgld = (pd.read_parquet("mrvi_ltn_sgld_output/z_latents.parquet")
               if Path("mrvi_ltn_sgld_output/z_latents.parquet").exists() else None)

h_dir_v2 = pd.read_parquet("mrvi_hurdle_v2_output/h_dirichlet_mean.parquet").set_index("sample_id")
p_obs_v2 = pd.read_parquet("mrvi_hurdle_v2_output/p_obs.parquet").set_index("sample_id")
h_dir_v3 = pd.read_parquet("mrvi_hurdle_v3_output/h_dirichlet_mean.parquet").set_index("sample_id")
p_obs_v3 = pd.read_parquet("mrvi_hurdle_v3_output/p_obs.parquet").set_index("sample_id")

shared_ids = (z_mrvi.index
              .intersection(z_h2.index)
              .intersection(z_h3.index)
              .intersection(z_ltn.index)
              .intersection(abund.index))
if _z_ltn2 is not None:
    shared_ids = shared_ids.intersection(_z_ltn2.index)
if _z_ltn_sgld is not None:
    shared_ids = shared_ids.intersection(_z_ltn_sgld.index)
print(f"Shared samples: {len(shared_ids)}")

abund_s  = abund.loc[shared_ids, SHARED].values.astype(np.float32)
meta_s   = meta.loc[shared_ids]
b_n_all  = torch.tensor(meta_s["batch_idx"].values, dtype=torch.long)

z_mrvi_arr = z_mrvi.loc[shared_ids].values.astype(np.float32)
h_dir_v2   = h_dir_v2.loc[shared_ids][SHARED].values.astype(np.float32)
p_obs_v2   = p_obs_v2.loc[shared_ids][SHARED].values.astype(np.float32)
h_dir_v3   = h_dir_v3.loc[shared_ids][SHARED].values.astype(np.float32)
p_obs_v3   = p_obs_v3.loc[shared_ids][SHARED].values.astype(np.float32)
psi_all    = psi_all.loc[shared_ids].values.astype(np.float32)

# ═══════════════════════════════════════════════════════════════════════════════
# 3. Tree matrices (LTN)
# ═══════════════════════════════════════════════════════════════════════════════

from mrvi_ltn.model import MrVILTN

# ── V1: point-estimate LTN (always loaded) ───────────────────────────────────
print("Loading LTN-v1 (point estimate) …")
pt_ltn  = torch.load("mrvi_ltn_v1_output/model.pt", map_location="cpu", weights_only=False)
ltn_cfg = pt_ltn["config"]
left_t  = pt_ltn["model_state"]["left_mask"]
par_t   = pt_ltn["model_state"]["parent_mask"]

ltn_model = MrVILTN(
    K=ltn_cfg["K"], n_nodes=ltn_cfg["n_nodes"],
    left_mask=left_t, parent_mask=par_t,
    L=ltn_cfg["L"], L_u=ltn_cfg["L_u"],
    n_samples=ltn_cfg["n_samples"], n_batches=ltn_cfg["n_batches"],
    n_age_cats=ltn_cfg["n_age_cats"],
    hidden_dim=ltn_cfg["hidden_dim"], emb_dim=ltn_cfg["emb_dim"],
    n_heads=ltn_cfg["n_heads"], ltn_rank=ltn_cfg.get("ltn_rank", 4),
    use_mog_prior=ltn_cfg.get("use_mog_prior", False),
    decoder_version=ltn_cfg.get("decoder_version", 1),
)
ltn_model.load_state_dict(pt_ltn["model_state"])
ltn_model.eval()

LEFT  = left_t.numpy().astype(np.float32)
RIGHT = (par_t - left_t).numpy().astype(np.float32)

ltn_taxa_ordered = open("mrvi_ltn_v1_output/taxa_used.txt").read().splitlines()
ltn_taxon_idx    = {t: i for i, t in enumerate(ltn_taxa_ordered)}
shared_ltn_cols  = [ltn_taxon_idx[t] for t in SHARED if t in ltn_taxon_idx]
LEFT_shared  = LEFT[:, shared_ltn_cols]
RIGHT_shared = RIGHT[:, shared_ltn_cols]

h_ltn_df = pd.read_parquet("mrvi_ltn_v1_output/h_latents.parquet")
ltn_meta = pd.read_parquet("mrvi_ltn_v1_output/metadata.parquet")

# ── V2: sample-specific covariance (loaded when mrvi_ltn_v2_output/ exists) ───
_HAS_V2 = Path("mrvi_ltn_v2_output/model.pt").exists()
if _HAS_V2:
    print("Loading LTN-v2 (sample-specific covariance) …")
    pt_ltn2  = torch.load("mrvi_ltn_v2_output/model.pt", map_location="cpu", weights_only=False)
    ltn_cfg2 = pt_ltn2["config"]
    left_t2  = pt_ltn2["model_state"]["left_mask"]
    par_t2   = pt_ltn2["model_state"]["parent_mask"]
    ltn_model2 = MrVILTN(
        K=ltn_cfg2["K"], n_nodes=ltn_cfg2["n_nodes"],
        left_mask=left_t2, parent_mask=par_t2,
        L=ltn_cfg2["L"], L_u=ltn_cfg2["L_u"],
        n_samples=ltn_cfg2["n_samples"], n_batches=ltn_cfg2["n_batches"],
        n_age_cats=ltn_cfg2["n_age_cats"],
        hidden_dim=ltn_cfg2["hidden_dim"], emb_dim=ltn_cfg2["emb_dim"],
        n_heads=ltn_cfg2["n_heads"], ltn_rank=ltn_cfg2.get("ltn_rank", 4),
        use_mog_prior=ltn_cfg2.get("use_mog_prior", False),
        decoder_version=ltn_cfg2.get("decoder_version", 1),
    )
    ltn_model2.load_state_dict(pt_ltn2["model_state"])
    ltn_model2.eval()
    ltn_taxa2       = open("mrvi_ltn_v2_output/taxa_used.txt").read().splitlines()
    ltn_taxon_idx2  = {t: i for i, t in enumerate(ltn_taxa2)}
    shared_ltn_cols2 = [ltn_taxon_idx2[t] for t in SHARED if t in ltn_taxon_idx2]
    LEFT2  = left_t2.numpy().astype(np.float32)
    RIGHT2 = (par_t2 - left_t2).numpy().astype(np.float32)
    LEFT_shared2  = LEFT2[:, shared_ltn_cols2]
    RIGHT_shared2 = RIGHT2[:, shared_ltn_cols2]
    h_ltn_df2 = pd.read_parquet("mrvi_ltn_v2_output/h_latents.parquet")
    ltn_meta2 = pd.read_parquet("mrvi_ltn_v2_output/metadata.parquet")
else:
    print("  mrvi_ltn_v2_output/ not found — skipping V2")

# ── SGLD: SGLD ensemble on v1 (loaded when mrvi_ltn_sgld_output/ exists) ─────
_HAS_SGLD = Path("mrvi_ltn_sgld_output/model.pt").exists()
if _HAS_SGLD:
    print("Loading LTN-SGLD (SGLD ensemble on v1) …")
    pt_ltn_sgld  = torch.load("mrvi_ltn_sgld_output/model.pt", map_location="cpu", weights_only=False)
    ltn_cfg_sgld = pt_ltn_sgld["config"]
    left_t_sgld  = pt_ltn_sgld["model_state"]["left_mask"]
    par_t_sgld   = pt_ltn_sgld["model_state"]["parent_mask"]
    ltn_model_sgld = MrVILTN(
        K=ltn_cfg_sgld["K"], n_nodes=ltn_cfg_sgld["n_nodes"],
        left_mask=left_t_sgld, parent_mask=par_t_sgld,
        L=ltn_cfg_sgld["L"], L_u=ltn_cfg_sgld["L_u"],
        n_samples=ltn_cfg_sgld["n_samples"], n_batches=ltn_cfg_sgld["n_batches"],
        n_age_cats=ltn_cfg_sgld["n_age_cats"],
        hidden_dim=ltn_cfg_sgld["hidden_dim"], emb_dim=ltn_cfg_sgld["emb_dim"],
        n_heads=ltn_cfg_sgld["n_heads"], ltn_rank=ltn_cfg_sgld.get("ltn_rank", 4),
        use_mog_prior=ltn_cfg_sgld.get("use_mog_prior", False),
        decoder_version=ltn_cfg_sgld.get("decoder_version", 1),
    )
    ltn_model_sgld.load_state_dict(pt_ltn_sgld["model_state"])
    ltn_model_sgld.eval()
    _DECODER_CHAIN  = pt_ltn_sgld.get("decoder_chain", None)
    ltn_taxa_sgld   = open("mrvi_ltn_sgld_output/taxa_used.txt").read().splitlines()
    ltn_taxon_idx_sgld = {t: i for i, t in enumerate(ltn_taxa_sgld)}
    shared_ltn_cols_sgld = [ltn_taxon_idx_sgld[t] for t in SHARED if t in ltn_taxon_idx_sgld]
    LEFT_sgld  = left_t_sgld.numpy().astype(np.float32)
    RIGHT_sgld = (par_t_sgld - left_t_sgld).numpy().astype(np.float32)
    LEFT_shared_sgld  = LEFT_sgld[:, shared_ltn_cols_sgld]
    RIGHT_shared_sgld = RIGHT_sgld[:, shared_ltn_cols_sgld]
    h_ltn_df_sgld = pd.read_parquet("mrvi_ltn_sgld_output/h_latents.parquet")
    ltn_meta_sgld = pd.read_parquet("mrvi_ltn_sgld_output/metadata.parquet")
    print(f"  SGLD chain: {len(_DECODER_CHAIN)} decoder samples" if _DECODER_CHAIN else "  No decoder chain found")
else:
    print("  mrvi_ltn_sgld_output/ not found — skipping SGLD")

# ═══════════════════════════════════════════════════════════════════════════════
# 4. Load MrVI decoder → h_n for all samples
# ═══════════════════════════════════════════════════════════════════════════════

mrvi_mod   = importlib.import_module("mrvi")
pt_mrvi    = torch.load("mrvi_output/model.pt", map_location="cpu", weights_only=False)
_STRIP     = {"n_mog_components", "prior_type"}
mrvi_cfg   = {k: v for k, v in pt_mrvi["config"].items() if k not in _STRIP}
mrvi_model = mrvi_mod.MrVI(**mrvi_cfg)
mrvi_model.load_state_dict(pt_mrvi["model_state"], strict=False)
mrvi_model.eval()
phi_mrvi = pt_mrvi["model_state"]["decoder.log_phi"].exp().item()

pt_h2   = torch.load("mrvi_hurdle_v2_output/model.pt", map_location="cpu", weights_only=False)
pt_h3   = torch.load("mrvi_hurdle_v3_output/model.pt", map_location="cpu", weights_only=False)
phi_v2  = pt_h2["model_state"]["decoder.log_phi"].exp().item()
phi_v3  = pt_h3["model_state"]["decoder.log_phi"].exp().item()
print(f"phi_mrvi={phi_mrvi:.1f}  phi_v2={phi_v2:.1f}  phi_v3={phi_v3:.1f}")

_cfg   = pt_mrvi["config"]
_prior = (_ARGS.prior.replace("gaussian","Isotropic Gaussian").replace("mog","MoG")
          if _ARGS.prior else _cfg.get("prior_type", "unknown"))
PARAM_STR = (f"Prior: {_prior}  |  L={_cfg.get('L',8)}, L_u={_cfg.get('L_u',4)}, "
             f"hidden={_cfg.get('hidden_dim',32)}  |  "
             f"φ_mrvi={phi_mrvi:.0f}, φ_v2={phi_v2:.0f}, φ_v3={phi_v3:.0f}  |  "
             f"n_taxa={K}, n_obs={len(shared_ids)}  |  "
             f"epochs={pt_mrvi.get('n_epochs',200)}, lr={pt_mrvi.get('lr',2e-3)}")
print(f"Params: {PARAM_STR}")

shared_col_idx = [taxa_mrvi.index(t) for t in SHARED]
h_mrvi_all = []
print("Running MrVI decoder …")
with torch.no_grad():
    for start in range(0, len(shared_ids), BATCH):
        z_b = torch.tensor(z_mrvi_arr[start:start+BATCH])
        b_b = b_n_all[start:start+BATCH]
        h_b, _, _, _ = mrvi_model.decoder(z_b, b_b)
        h_mrvi_all.append(h_b[:, shared_col_idx].cpu().numpy())
h_mrvi_all = np.concatenate(h_mrvi_all, axis=0)
row_sums   = h_mrvi_all.sum(axis=1, keepdims=True).clip(min=1e-9)
h_mrvi_all = h_mrvi_all / row_sums

# ═══════════════════════════════════════════════════════════════════════════════
# 5. Sample from each model's posterior predictive
# ═══════════════════════════════════════════════════════════════════════════════

idx    = np.sort(RNG.choice(len(shared_ids), N_GEN, replace=False))
X_real = abund_s[idx]

def sample_hurdle(h_norm, p_obs, phi, rng, K, n_reads=None):
    N = len(h_norm)
    X = np.zeros((N, K), dtype=np.float32)
    for i in range(N):
        presence = rng.binomial(1, p_obs[i].clip(0, 1))
        if presence.sum() == 0:
            presence[rng.integers(0, K)] = 1
        # Build alpha only for present taxa; absent taxa get 0 in pi.
        alpha_i      = (h_norm[i] * presence * phi).clip(min=1e-6)
        pi_full      = rng.dirichlet(alpha_i.astype(np.float64)) * presence
        total        = pi_full.sum()
        pi_full      = pi_full / total if total > 1e-9 else pi_full
        if n_reads is not None:
            counts   = rng.multinomial(n_reads, pi_full.astype(np.float64))
            x_i      = counts.astype(np.float32) / n_reads
        else:
            x_i = pi_full.astype(np.float32)
        X[i] = x_i
    return X

print("Sampling MrVI …")
# MrVI uses Dirichlet-Multinomial: sample π ~ Dir(α) then x ~ Multinomial(N, π).
# Skipping the multinomial step produces all-positive proportions (richness=K always),
# which is not the correct posterior predictive and makes MrVI look degenerate.
alpha_mrvi = (h_mrvi_all[idx] * phi_mrvi).astype(np.float64) + 1e-4
pi_mrvi    = np.array([RNG.dirichlet(a) for a in alpha_mrvi])
X_mrvi     = (np.array([RNG.multinomial(N_READS, pi_mrvi[i])
                         for i in range(N_GEN)], dtype=np.float32) / N_READS)

print("Sampling Hurdle-v2 …")
h_v2 = h_dir_v2[idx] / h_dir_v2[idx].sum(axis=1, keepdims=True).clip(min=1e-9)
X_h2 = sample_hurdle(h_v2, p_obs_v2[idx], phi_v2, RNG, K, n_reads=N_READS)

print("Sampling Hurdle-v3 …")
h_v3 = h_dir_v3[idx] / h_dir_v3[idx].sum(axis=1, keepdims=True).clip(min=1e-9)
X_h3 = sample_hurdle(h_v3, p_obs_v3[idx], phi_v3, RNG, K, n_reads=N_READS)

print("Sampling LTN V1 (point estimate) …")
h_sub = torch.tensor(
    h_ltn_df.loc[shared_ids[idx]].values, dtype=torch.float32
)
b_sub = torch.tensor(
    ltn_meta.loc[shared_ids[idx], "batch_idx"].values, dtype=torch.long
)
with torch.no_grad():
    mu, U, log_d = ltn_model.ltn_decoder(h_sub, b_sub)
    r    = ltn_model.ltn_decoder.rank
    eps1 = torch.randn(len(idx), r)
    eps2 = torch.randn_like(mu)
    psi_sampled = (mu
                   + (U @ eps1.unsqueeze(-1)).squeeze(-1)
                   + (0.5 * log_d).exp() * eps2)
psi_sub    = psi_sampled.numpy()
log_theta  = -np.logaddexp(0, -psi_sub)
log_1mt    = -np.logaddexp(0,  psi_sub)
log_p_leaf = log_theta @ LEFT_shared + log_1mt @ RIGHT_shared
p_leaf     = np.exp(log_p_leaf).astype(np.float64)
p_leaf    /= p_leaf.sum(axis=1, keepdims=True)
p_leaf     = p_leaf.clip(0)
X_ltn = np.array([RNG.multinomial(N_READS, p_leaf[i]).astype(np.float32)
                   for i in range(N_GEN)]) / N_READS

if _HAS_V2:
    print("Sampling LTN-v2 (sample-specific covariance, point estimate) …")
    h_sub2 = torch.tensor(
        h_ltn_df2.loc[shared_ids[idx]].values, dtype=torch.float32
    )
    b_sub2 = torch.tensor(
        ltn_meta2.loc[shared_ids[idx], "batch_idx"].values, dtype=torch.long
    )
    with torch.no_grad():
        mu2, U2, log_d2 = ltn_model2.ltn_decoder(h_sub2, b_sub2)
        r2 = ltn_model2.ltn_decoder.rank
        eps1_2 = torch.randn(len(idx), r2)
        eps2_2 = torch.randn_like(mu2)
        psi_sampled2 = (mu2
                        + (U2 @ eps1_2.unsqueeze(-1)).squeeze(-1)
                        + (0.5 * log_d2).exp() * eps2_2)
    psi_sub2   = psi_sampled2.numpy()
    log_theta2  = -np.logaddexp(0, -psi_sub2)
    log_1mt2    = -np.logaddexp(0,  psi_sub2)
    log_p_leaf2 = log_theta2 @ LEFT_shared2 + log_1mt2 @ RIGHT_shared2
    p_leaf2     = np.exp(log_p_leaf2).astype(np.float64)
    p_leaf2    /= p_leaf2.sum(axis=1, keepdims=True)
    p_leaf2     = p_leaf2.clip(0)
    X_ltn2 = np.array([RNG.multinomial(N_READS, p_leaf2[i]).astype(np.float32)
                       for i in range(N_GEN)]) / N_READS

if _HAS_SGLD:
    print("Sampling LTN-SGLD (SGLD ensemble, v1 decoder) …")
    from mrvi_ltn.sgld import ensemble_leaf_probs
    h_sub_sgld = torch.tensor(
        h_ltn_df_sgld.loc[shared_ids[idx]].values, dtype=torch.float32
    )
    b_sub_sgld = torch.tensor(
        ltn_meta_sgld.loc[shared_ids[idx], "batch_idx"].values, dtype=torch.long
    )
    X_ltn_sgld = ensemble_leaf_probs(
        ltn_model_sgld, _DECODER_CHAIN,
        h_sub_sgld, b_sub_sgld,
        left_mat=LEFT_shared_sgld, right_mat=RIGHT_shared_sgld,
        n_reads=N_READS, rng=RNG,
    )

# ═══════════════════════════════════════════════════════════════════════════════
# 6. Diversity + per-taxon metrics
# ═══════════════════════════════════════════════════════════════════════════════

def sample_metrics(X):
    shannon  = np.array([scipy_entropy(x[x > 0]) for x in X])
    richness = (X > 0).sum(axis=1).astype(float)
    zero_frac= (X == 0).mean(axis=1)
    return shannon, richness, zero_frac

print("Computing diversity metrics …")
s_real, r_real, z_real   = sample_metrics(X_real)
s_mrvi, r_mrvi, z_mrvi_  = sample_metrics(X_mrvi)
s_h2,   r_h2,   z_h2_    = sample_metrics(X_h2)
s_h3,   r_h3,   z_h3_    = sample_metrics(X_h3)
s_ltn,  r_ltn,  z_ltn_   = sample_metrics(X_ltn)
if _HAS_V2:
    s_ltn2, r_ltn2, z_ltn2_ = sample_metrics(X_ltn2)
if _HAS_SGLD:
    s_ltn_sgld, r_ltn_sgld, z_ltn_sgld_ = sample_metrics(X_ltn_sgld)

eps = 1e-7
mean_real = X_real.mean(0)

def taxon_pearsonr(a, b):
    r, _ = pearsonr(np.log10(a + eps), np.log10(b + eps))
    return r

def taxon_rmse(a, b):
    return np.sqrt(np.mean((np.log10(a + eps) - np.log10(b + eps))**2))

# Bray-Curtis
def bc_matrix(A, B=None):
    if B is None: B = A
    min_ab = np.minimum(A[:, None, :], B[None, :, :]).sum(-1)
    denom  = A.sum(-1)[:, None] + B.sum(-1)[None, :]
    return 1 - 2 * min_ab / np.where(denom == 0, 1, denom)

N_BC  = 400
bc_i  = RNG.choice(N_GEN, N_BC, replace=False)
Xr, Xm, Xh2, Xh3, Xl = (X_real[bc_i], X_mrvi[bc_i],
                          X_h2[bc_i], X_h3[bc_i], X_ltn[bc_i])
Xl2 = X_ltn2[bc_i] if _HAS_V2 else None
Xl_sgld = X_ltn_sgld[bc_i] if _HAS_SGLD else None

print("Computing Bray-Curtis …")
bc_rr   = bc_matrix(Xr)[np.triu_indices(N_BC, k=1)]
bc_rm   = bc_matrix(Xr, Xm).ravel()
bc_rh2  = bc_matrix(Xr, Xh2).ravel()
bc_rh3  = bc_matrix(Xr, Xh3).ravel()
bc_rl   = bc_matrix(Xr, Xl).ravel()
bc_mm   = bc_matrix(Xm)[np.triu_indices(N_BC, k=1)]
bc_h2h2 = bc_matrix(Xh2)[np.triu_indices(N_BC, k=1)]
bc_h3h3 = bc_matrix(Xh3)[np.triu_indices(N_BC, k=1)]
bc_ll   = bc_matrix(Xl)[np.triu_indices(N_BC, k=1)]
if _HAS_V2:
    bc_rl2  = bc_matrix(Xr, Xl2).ravel()
    bc_l2l2 = bc_matrix(Xl2)[np.triu_indices(N_BC, k=1)]
if _HAS_SGLD:
    bc_rl_sgld  = bc_matrix(Xr, Xl_sgld).ravel()
    bc_l_sgld_l_sgld = bc_matrix(Xl_sgld)[np.triu_indices(N_BC, k=1)]

MODEL_STATS = [
    ("MrVI",      X_mrvi, s_mrvi, r_mrvi, z_mrvi_, bc_rm),
    ("Hurdle-v2", X_h2,   s_h2,   r_h2,   z_h2_,   bc_rh2),
    ("Hurdle-v3", X_h3,   s_h3,   r_h3,   z_h3_,   bc_rh3),
    ("LTN-v1",    X_ltn,  s_ltn,  r_ltn,  z_ltn_,  bc_rl),
]
if _HAS_V2:
    MODEL_STATS.append(("LTN-v2", X_ltn2, s_ltn2, r_ltn2, z_ltn2_, bc_rl2))
if _HAS_SGLD:
    MODEL_STATS.append(("LTN-SGLD", X_ltn_sgld, s_ltn_sgld, r_ltn_sgld, z_ltn_sgld_, bc_rl_sgld))

print("\n  Model         Shannon KS  Richness KS  ZeroFrac KS  Taxon r   RMSE")
for m, Xg, sg, rg, zg, _ in MODEL_STATS:
    ks_s = ks_2samp(s_real, sg).statistic
    ks_r = ks_2samp(r_real, rg).statistic
    ks_z = ks_2samp(z_real, zg).statistic
    r_t  = taxon_pearsonr(mean_real, Xg.mean(0))
    rmse = taxon_rmse(mean_real, Xg.mean(0))
    print(f"  {m:<13} {ks_s:.3f}       {ks_r:.3f}        {ks_z:.3f}        {r_t:.3f}    {rmse:.3f}")

# ═══════════════════════════════════════════════════════════════════════════════
# 7. Plot
# ═══════════════════════════════════════════════════════════════════════════════

MODEL_COL = {
    "Real":       "#9467bd",
    "MrVI":       "#1f77b4",
    "Hurdle-v2":  "#ff7f0e",
    "Hurdle-v3":  "#2ca02c",
    "LTN-v1":     "#d62728",
    "LTN-v2":     "#e377c2",   # pink
    "LTN-SGLD":   "#8c564b",   # brown
}
MODEL_LS = {
    "Real":       "-",
    "MrVI":       "--",
    "Hurdle-v2":  ":",
    "Hurdle-v3":  "-.",
    "LTN-v1":     (0, (3, 1, 1, 1)),
    "LTN-v2":     (0, (2, 1, 1, 1)),  # dash-dot
    "LTN-SGLD":   (0, (5, 1)),  # long dash
}

# 2 rows × 6 cols: row 0 = [3 KDE, BC ECDF, table, blank]
#                  row 1 = [MrVI, H-v2, H-v3, LTN, LTN-SGLD, blank]
# When V2 is absent axes[1,4] is left blank; axes[0,5] always blank.
n_cols = 6
fig, axes = plt.subplots(2, n_cols, figsize=(40, 12))
fig.patch.set_facecolor("#f7f7f7")
fig.subplots_adjust(hspace=0.38, wspace=0.28,
                    left=0.03, right=0.99, top=0.91, bottom=0.07)
_model_line = ("MrVI · Hurdle-v2 · Hurdle-v3 · LTN-v1"
               + (" · LTN-v2" if _HAS_V2 else "")
               + (" · LTN-SGLD" if _HAS_SGLD else ""))
fig.suptitle(
    f"Posterior predictive check  ·  {RUN_TS}\n"
    f"{_model_line}\n"
    f"{PARAM_STR}",
    fontsize=9, fontweight="bold", y=0.985,
)

TITLE_KW = dict(fontsize=10.5, fontweight="bold", pad=5)
TICK_KW  = dict(labelsize=8)

def kde_panel(ax, data_dict, xlabel, title, xlog=False):
    # Pre-process all arrays so we can compute a shared x range.
    processed = {}
    for name, vals in data_dict.items():
        v = np.log10(vals + 1e-9) if xlog else vals
        processed[name] = v[np.isfinite(v)]

    all_finite = [v for v in processed.values() if len(v) > 0]
    if not all_finite:
        return
    g_min = min(v.min() for v in all_finite)
    g_max = max(v.max() for v in all_finite)
    pad   = max((g_max - g_min) * 0.04, 0.02)
    xs    = np.linspace(g_min - pad, g_max + pad, 400)

    peak_densities = []
    for name, v in processed.items():
        if len(v) == 0:
            continue
        n_unique = len(np.unique(v))
        if n_unique < 2:
            ax.axvline(v[0], color=MODEL_COL[name], ls=MODEL_LS[name],
                       lw=1.8, label=name, alpha=0.85)
            continue
        kde = gaussian_kde(v, bw_method="scott")
        ys  = kde(xs)
        peak_densities.append(ys.max())
        ax.plot(xs, ys, color=MODEL_COL[name], ls=MODEL_LS[name],
                lw=1.8, label=name)

    # Cap y-axis so a near-degenerate spike doesn't dwarf the real distribution.
    # Use the 2nd-largest peak so one outlier model doesn't set the scale.
    if len(peak_densities) >= 2:
        sorted_peaks = sorted(peak_densities)
        cap = sorted_peaks[-2] * 1.4
        ax.set_ylim(bottom=0, top=cap)
    elif peak_densities:
        ax.set_ylim(bottom=0)

    xlabel_str = f"log₁₀({xlabel})" if xlog else xlabel
    ax.set_xlabel(xlabel_str, fontsize=8)
    ax.set_ylabel("Density", fontsize=8)
    ax.set_title(title, **TITLE_KW)
    ax.tick_params(**TICK_KW)
    ax.spines[["top","right"]].set_visible(False)

# Row 0: KDE panels — include V2 when available
_v2_shannon = {"LTN-SGLD": s_ltn2} if _HAS_V2 else {}
_v2_rich    = {"LTN-SGLD": r_ltn2} if _HAS_V2 else {}
_v2_zero    = {"LTN-SGLD": z_ltn2_} if _HAS_V2 else {}

kde_panel(axes[0,0],
          {"Real": s_real, "MrVI": s_mrvi, "Hurdle-v2": s_h2,
           "Hurdle-v3": s_h3, "MrVI-LTN": s_ltn, **_v2_shannon},
          "Shannon entropy", "Shannon α-diversity")
axes[0,0].legend(fontsize=7.5, framealpha=0.6)

kde_panel(axes[0,1],
          {"Real": r_real, "MrVI": r_mrvi, "Hurdle-v2": r_h2,
           "Hurdle-v3": r_h3, "MrVI-LTN": r_ltn, **_v2_rich},
          "Observed richness", "Observed richness")

kde_panel(axes[0,2],
          {"Real": z_real, "MrVI": z_mrvi_, "Hurdle-v2": z_h2_,
           "Hurdle-v3": z_h3_, "MrVI-LTN": z_ltn_, **_v2_zero},
          "Zero fraction", "Per-sample zero fraction")

# Bray-Curtis ECDF
ax_bc = axes[0,3]
_bc_entries = [
    (bc_rr,   "Real–Real",       MODEL_COL["Real"],      "-"),
    (bc_rm,   "Real–MrVI",       MODEL_COL["MrVI"],      "--"),
    (bc_rh2,  "Real–Hurdle-v2",  MODEL_COL["Hurdle-v2"], ":"),
    (bc_rh3,  "Real–Hurdle-v3",  MODEL_COL["Hurdle-v3"], "-."),
    (bc_rl,   "Real–LTN",        MODEL_COL["MrVI-LTN"],  (0,(3,1,1,1))),
    (bc_mm,   "MrVI–MrVI",       MODEL_COL["MrVI"],      "--"),
    (bc_h2h2, "H-v2–H-v2",       MODEL_COL["Hurdle-v2"], ":"),
    (bc_h3h3, "H-v3–H-v3",       MODEL_COL["Hurdle-v3"], "-."),
    (bc_ll,   "LTN–LTN",         MODEL_COL["MrVI-LTN"],  (0,(3,1,1,1))),
]
if _HAS_V2:
    _bc_entries += [
        (bc_rl2,   "Real–LTN-SGLD", MODEL_COL["LTN-SGLD"], (0,(5,1))),
        (bc_l2l2,  "SGLD–SGLD",     MODEL_COL["LTN-SGLD"], (0,(5,1))),
    ]
for vals, label, color, ls in _bc_entries:
    xs = np.sort(vals)
    ys = np.arange(1, len(xs)+1) / len(xs)
    is_cross = label.startswith("Real–")
    lw    = 1.8 if is_cross else 0.75
    alpha = 0.9 if is_cross else 0.45
    ax_bc.plot(xs, ys, color=color, ls=ls, lw=lw, label=label, alpha=alpha)

ax_bc.set_xlabel("Bray-Curtis dissimilarity", fontsize=8)
ax_bc.set_ylabel("ECDF", fontsize=8)
ax_bc.set_title("Bray-Curtis ECDF", **TITLE_KW)
ax_bc.tick_params(**TICK_KW)
ax_bc.spines[["top","right"]].set_visible(False)
ax_bc.legend(fontsize=6.0, framealpha=0.6, loc="upper left")

# Row 1: per-taxon scatter
def taxon_scatter(ax, real, gen, model_name, color):
    xr = np.log10(real + eps)
    xg = np.log10(gen  + eps)
    r, _  = pearsonr(xr, xg)
    rmse  = np.sqrt(np.mean((xr - xg)**2))
    ax.scatter(xr, xg, s=14, alpha=0.7, color=color, linewidths=0, rasterized=True)
    lims = [min(xr.min(), xg.min()) - 0.2, max(xr.max(), xg.max()) + 0.2]
    ax.plot(lims, lims, "k--", lw=0.8, alpha=0.5)
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel("Real mean (log₁₀)", fontsize=8)
    ax.set_ylabel("Generated mean (log₁₀)", fontsize=8)
    ax.set_title(f"{model_name}\nr={r:.3f}  RMSE={rmse:.3f}", **TITLE_KW)
    ax.tick_params(**TICK_KW)
    ax.spines[["top","right"]].set_visible(False)

taxon_scatter(axes[1,0], mean_real, X_mrvi.mean(0), "MrVI",      MODEL_COL["MrVI"])
taxon_scatter(axes[1,1], mean_real, X_h2.mean(0),   "Hurdle-v2", MODEL_COL["Hurdle-v2"])
taxon_scatter(axes[1,2], mean_real, X_h3.mean(0),   "Hurdle-v3", MODEL_COL["Hurdle-v3"])
taxon_scatter(axes[1,3], mean_real, X_ltn.mean(0),  "MrVI-LTN",  MODEL_COL["MrVI-LTN"])
if _HAS_V2:
    taxon_scatter(axes[1,4], mean_real, X_ltn2.mean(0), "LTN-SGLD", MODEL_COL["LTN-SGLD"])
else:
    axes[1,4].axis("off")
axes[1,5].axis("off")

# Summary table — row 0, col 4; spans into col 5 visually via wide figsize
ax_tbl = axes[0,4]
ax_tbl.axis("off")
axes[0,5].axis("off")   # blank beside table
rows_tbl = []
for m, Xg, sg, rg, zg, bc_cross in MODEL_STATS:
    ks_s  = ks_2samp(s_real, sg).statistic
    ks_r  = ks_2samp(r_real, rg).statistic
    ks_z  = ks_2samp(z_real, zg).statistic
    r_t   = taxon_pearsonr(mean_real, Xg.mean(0))
    rmse_t= taxon_rmse(mean_real, Xg.mean(0))
    rows_tbl.append([m, f"{ks_s:.3f}", f"{ks_r:.3f}", f"{ks_z:.3f}",
                     f"{r_t:.3f}", f"{rmse_t:.3f}", f"{np.median(bc_cross):.3f}"])

col_labels = ["Model", "KS Shannon↓", "KS Richness↓",
              "KS ZeroFrac↓", "Taxon r↑", "Taxon RMSE↓", "BC median↓"]
tbl = ax_tbl.table(cellText=rows_tbl, colLabels=col_labels,
                   cellLoc="center", loc="center")
tbl.auto_set_font_size(False)
tbl.set_fontsize(8)
tbl.scale(1.0, 1.6)

best_fn = {1: min, 2: min, 3: min, 4: max, 5: min, 6: min}
for col_j, fn in best_fn.items():
    vals = [float(rows_tbl[r][col_j]) for r in range(len(MODEL_STATS))]
    best = fn(vals)
    for r in range(len(MODEL_STATS)):
        if float(rows_tbl[r][col_j]) == best:
            tbl[(r+1, col_j)].set_facecolor("#c8f7c5")

ax_tbl.set_title("Summary  (green = best per metric)", **TITLE_KW)

out = OUT_DIR / "generative_quality.png"
fig.savefig(out, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"\nSaved → {out}")
