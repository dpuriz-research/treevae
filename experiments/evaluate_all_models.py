"""
evaluate_all_models.py
Combined evaluation of all 7 MrVI variants:
  MrVI  ·  Hurdle-v2  ·  Hurdle-v3  ·  MrVI-LTN-v1  ·  MrVI-LTN-v2  ·  LTN-SGLD-v1

Metrics
-------
  1. Generative quality: Shannon entropy, richness, zero fraction, per-taxon mean, Bray-Curtis
  2. MMD² in CLR space (unconditional + conditional on disease)
  3. Neural-network disease classifier C2ST
  4. UMAP visualizations

Outputs
-------
  evaluate_all_output/<YYYY-MM-DD_HHMMSS>/
      generative_quality.png
      mmd_results.csv
      mmd_summary.png
      mmd_heatmap.png
      classifier_accuracy.png
      umap_unconditional.png
      umap_conditional.png
"""

import sys, warnings, importlib, math, argparse, json
warnings.filterwarnings("ignore")

from datetime import datetime
from pathlib import Path

_ap = argparse.ArgumentParser()
_ap.add_argument("--prior", choices=["gaussian","mog"], default=None,
                 help="Override prior label shown on plots (default: read from checkpoint)")
_ARGS = _ap.parse_args()

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import umap as umap_lib
from scipy.special import expit as sigmoid
from scipy.stats import ks_2samp, pearsonr, entropy as scipy_entropy, gaussian_kde
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

sys.path.insert(0, ".")

# ═══════════════════════════════════════════════════════════════════════════════
# Reproducibility: Set all random seeds for consistent results across runs
# ═══════════════════════════════════════════════════════════════════════════════
SEED = 3321

RNG = np.random.default_rng(SEED)  # Modern numpy API for reproducibility
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
# Note: Using np.random.default_rng (modern API) ensures reproducibility
# All sampling (indices, posterior predictive, etc.) uses this seeded RNG

RUN_TS  = datetime.now().strftime("%Y-%m-%d_%H%M%S")
OUT_DIR = Path("evaluate_all_output") / RUN_TS
OUT_DIR.mkdir(parents=True, exist_ok=True)
print(f"Output directory: {OUT_DIR}\nRandom seed: {SEED} (for reproducibility)")
N_GEN   = 3000  # Number of generated samples to evaluate
BATCH   = 512   # Batch size for inference
N_READS = 10_000  # Sequencing depth for multinomial sampling

MODEL_COLORS = {
    "Real":         "#9467bd",
    "MrVI":         "#1f77b4",
    "Hurdle-v2":    "#ff7f0e",
    "Hurdle-v3":    "#2ca02c",
    "LTN-v1":       "#d62728",
    "LTN-v2":       "#e377c2",   # pink
    "LTN-SGLD":     "#8c564b",   # brown
}

# ═══════════════════════════════════════════════════════════════════════════════
# 1. Shared taxa alignment
# ═══════════════════════════════════════════════════════════════════════════════

taxa_mrvi = pd.read_csv("mrvi_output/feature_taxa.csv")["taxon"].tolist()
taxa_ltn_v1 = open("mrvi_ltn_v1_output/taxa_used.txt").read().splitlines()
SHARED = [t for t in taxa_mrvi if t in set(taxa_ltn_v1)]
K = len(SHARED)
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

# Load latents and disease info
z_mrvi = pd.read_parquet("mrvi_output/z_latents.parquet").set_index("sample_id")
z_h2   = pd.read_parquet("mrvi_hurdle_v2_output/z_latents.parquet").set_index("sample_id")
z_h3   = pd.read_parquet("mrvi_hurdle_v3_output/z_latents.parquet").set_index("sample_id")
z_ltn_v1 = pd.read_parquet("mrvi_ltn_v1_output/z_latents.parquet")
psi_ltn_v1 = pd.read_parquet("mrvi_ltn_v1_output/psi_means.parquet")

h_dir_v2 = pd.read_parquet("mrvi_hurdle_v2_output/h_dirichlet_mean.parquet").set_index("sample_id")
p_obs_v2 = pd.read_parquet("mrvi_hurdle_v2_output/p_obs.parquet").set_index("sample_id")
h_dir_v3 = pd.read_parquet("mrvi_hurdle_v3_output/h_dirichlet_mean.parquet").set_index("sample_id")
p_obs_v3 = pd.read_parquet("mrvi_hurdle_v3_output/p_obs.parquet").set_index("sample_id")

# SGLD and v2 disabled for now
_HAS_SGLD = False
_HAS_V2 = False

z_ltn_v2 = None
psi_ltn_v2 = None

# if _HAS_SGLD:
#     z_ltn_sgld = pd.read_parquet("mrvi_ltn_sgld_output/z_latents.parquet")
#     psi_ltn_sgld = pd.read_parquet("mrvi_ltn_sgld_output/psi_means.parquet")
# else:
z_ltn_sgld = None
psi_ltn_sgld = None

# Find shared samples across all available models
shared_ids = (z_mrvi.index
              .intersection(z_h2.index)
              .intersection(z_h3.index)
              .intersection(z_ltn_v1.index)
              .intersection(abund.index))
if z_ltn_v2 is not None:
    shared_ids = shared_ids.intersection(z_ltn_v2.index)
if z_ltn_sgld is not None:
    shared_ids = shared_ids.intersection(z_ltn_sgld.index)
print(f"Shared samples: {len(shared_ids)}")

abund_s = abund.loc[shared_ids, SHARED].values.astype(np.float32)
meta_s  = meta.loc[shared_ids]
b_n_all = torch.tensor(meta_s["batch_idx"].values, dtype=torch.long)
s_n_all = meta_s["sample_idx"].values.astype(np.int64)
disease_labels = meta_s["sample_label"].values

z_mrvi_arr = z_mrvi.loc[shared_ids].values.astype(np.float32)
h_dir_v2   = h_dir_v2.loc[shared_ids][SHARED].values.astype(np.float32)
p_obs_v2   = p_obs_v2.loc[shared_ids][SHARED].values.astype(np.float32)
h_dir_v3   = h_dir_v3.loc[shared_ids][SHARED].values.astype(np.float32)
p_obs_v3   = p_obs_v3.loc[shared_ids][SHARED].values.astype(np.float32)
psi_ltn_v1_arr = psi_ltn_v1.loc[shared_ids].values.astype(np.float32)

if z_ltn_v2 is not None:
    psi_ltn_v2_arr = psi_ltn_v2.loc[shared_ids].values.astype(np.float32)
else:
    psi_ltn_v2_arr = None

if z_ltn_sgld is not None:
    psi_ltn_sgld_arr = psi_ltn_sgld.loc[shared_ids].values.astype(np.float32)
else:
    psi_ltn_sgld_arr = None

# ═══════════════════════════════════════════════════════════════════════════════
# 3. Load LTN models
# ═══════════════════════════════════════════════════════════════════════════════

from mrvi_ltn.model import MrVILTN

def _load_ltn(ckpt_dir):
    ckpt_dir = Path(ckpt_dir)
    pt = torch.load(ckpt_dir / "model.pt", map_location="cpu", weights_only=False)
    cfg = pt["config"]
    lt = pt["model_state"]["left_mask"]
    par = pt["model_state"]["parent_mask"]
    mdl = MrVILTN(
        K=cfg["K"], n_nodes=cfg["n_nodes"], left_mask=lt, parent_mask=par,
        L=cfg["L"], L_u=cfg["L_u"],
        n_samples=cfg["n_samples"], n_batches=cfg["n_batches"],
        n_age_cats=cfg["n_age_cats"],
        hidden_dim=cfg["hidden_dim"], emb_dim=cfg["emb_dim"],
        n_heads=cfg["n_heads"], ltn_rank=cfg.get("ltn_rank", 4),
        use_mog_prior=cfg.get("use_mog_prior", False),
        decoder_version=cfg.get("decoder_version", 1),
    )
    mdl.load_state_dict(pt["model_state"])
    mdl.eval()
    taxa = open(ckpt_dir / "taxa_used.txt").read().splitlines()
    t_idx = {t: i for i, t in enumerate(taxa)}
    cols = [t_idx[t] for t in SHARED if t in t_idx]
    L_mat = lt.numpy().astype(np.float32)[:, cols]
    R_mat = (par - lt).numpy().astype(np.float32)[:, cols]
    h_df = pd.read_parquet(ckpt_dir / "h_latents.parquet")
    meta_df = pd.read_parquet(ckpt_dir / "metadata.parquet")
    chain = pt.get("decoder_chain", None)
    return mdl, L_mat, R_mat, h_df, meta_df, chain

print("Loading LTN models ...")
ltn_v1_model, LEFT_v1, RIGHT_v1, h_ltn_v1_df, ltn_v1_meta, _ = \
    _load_ltn("mrvi_ltn_v1_output")

if _HAS_V2:
    print("  Loading LTN-v2 (sample-specific covariance) ...")
    ltn_v2_model, LEFT_v2, RIGHT_v2, h_ltn_v2_df, ltn_v2_meta, _ = \
        _load_ltn("mrvi_ltn_v2_output")
else:
    ltn_v2_model = None

if _HAS_SGLD:
    print("  Loading LTN-SGLD (SGLD ensemble) ...")
    ltn_sgld_model, LEFT_sgld, RIGHT_sgld, h_ltn_sgld_df, ltn_sgld_meta, _DECODER_CHAIN = \
        _load_ltn("mrvi_ltn_sgld_output")
    print(f"  SGLD chain: {len(_DECODER_CHAIN)} decoder samples")
else:
    ltn_sgld_model = None

# ═══════════════════════════════════════════════════════════════════════════════
# 4. Load MrVI decoder
# ═══════════════════════════════════════════════════════════════════════════════

mrvi_mod = importlib.import_module("mrvi")
pt_mrvi = torch.load("mrvi_output/model.pt", map_location="cpu", weights_only=False)
_STRIP = {"n_mog_components", "prior_type"}
mrvi_cfg = {k: v for k, v in pt_mrvi["config"].items() if k not in _STRIP}
mrvi_model = mrvi_mod.MrVI(**mrvi_cfg)
mrvi_model.load_state_dict(pt_mrvi["model_state"], strict=False)
mrvi_model.eval()
phi_mrvi = pt_mrvi["model_state"]["decoder.log_phi"].exp().item()

pt_h2 = torch.load("mrvi_hurdle_v2_output/model.pt", map_location="cpu", weights_only=False)
pt_h3 = torch.load("mrvi_hurdle_v3_output/model.pt", map_location="cpu", weights_only=False)
phi_v2 = pt_h2["model_state"]["decoder.log_phi"].exp().item()
phi_v3 = pt_h3["model_state"]["decoder.log_phi"].exp().item()
print(f"φ values: mrvi={phi_mrvi:.1f}, v2={phi_v2:.1f}, v3={phi_v3:.1f}")

# Build parameter annotation
_cfg = pt_mrvi["config"]
_prior = (_ARGS.prior.replace("gaussian","Isotropic Gaussian").replace("mog","MoG")
          if _ARGS.prior else _cfg.get("prior_type", "unknown"))
_L, _Lu = _cfg.get("L", 8), _cfg.get("L_u", 4)
_hd = _cfg.get("hidden_dim", 32)
_ep = pt_mrvi.get("n_epochs", 200)
_lr = pt_mrvi.get("lr", 2e-3)
_bs = pt_mrvi.get("batch_size", 256)

PARAM_STR = (f"Prior: {_prior}  |  L={_L}, L_u={_Lu}, hidden={_hd}  |  "
             f"φ_mrvi={phi_mrvi:.0f}, φ_v2={phi_v2:.0f}, φ_v3={phi_v3:.0f}  |  "
             f"n_taxa={K}, n_obs={len(shared_ids)}  |  "
             f"epochs={_ep}, lr={_lr}, batch={_bs}")
print(f"Params: {PARAM_STR}")

# ═══════════════════════════════════════════════════════════════════════════════
# 5. Sample from each model's posterior predictive
# ═══════════════════════════════════════════════════════════════════════════════

idx = np.sort(RNG.choice(len(shared_ids), N_GEN, replace=False))
X_real = abund_s[idx]
d_gen = disease_labels[idx]

def sample_hurdle(h_norm, p_obs, phi, rng, K):
    N = len(h_norm)
    X = np.zeros((N, K), dtype=np.float32)
    for i in range(N):
        gated = rng.binomial(1, 1.0 - p_obs[i]).astype(np.bool_)
        if gated.any():
            alpha = h_norm[i, gated] * phi
            x_counts = rng.dirichlet(alpha)
            depth = rng.poisson(N_READS)
            x_scaled = np.round(x_counts * depth).astype(np.int32)
            X[i, gated] = x_scaled.astype(np.float32) / depth if depth > 0 else 0
    return X

def sample_ltn(psi, left, right, rng, K):
    """Sample from LTN via tree binomial decisions."""
    N = len(psi)
    X = np.zeros((N, K), dtype=np.float32)
    n_nodes = left.shape[0]

    for i in range(N):
        # For each sample, compute leaf probabilities from tree structure
        log_theta = -np.logaddexp(0, -psi[i])      # log σ(ψ)
        log_1mt = -np.logaddexp(0, psi[i])         # log(1-σ(ψ))

        # Log-odds for reaching each leaf: sum of left/right decisions
        log_p_leaf = np.zeros(K)
        for k in range(K):
            log_p_leaf[k] = np.dot(log_theta, left[:, k]) + np.dot(log_1mt, right[:, k])

        # Convert to probabilities and sample
        p_leaf = np.exp(log_p_leaf)
        p_leaf = p_leaf / p_leaf.sum()
        p_leaf = p_leaf.clip(0)

        counts = rng.multinomial(N_READS, p_leaf)
        X[i] = counts.astype(np.float32) / N_READS

    return X

print("\nGenerating samples from all models ...")
# MrVI
shared_col_idx = [taxa_mrvi.index(t) for t in SHARED]
h_mrvi_all = []
with torch.no_grad():
    for start in range(0, len(shared_ids), BATCH):
        z_b = torch.tensor(z_mrvi_arr[start:start+BATCH])
        b_b = b_n_all[start:start+BATCH]
        h_b, _, _, _ = mrvi_model.decoder(z_b, b_b)
        h_mrvi_all.append(h_b[:, shared_col_idx].cpu().numpy())
h_mrvi_all = np.concatenate(h_mrvi_all, axis=0)
h_mrvi_all = h_mrvi_all / h_mrvi_all.sum(axis=1, keepdims=True).clip(min=1e-9)
X_mrvi = sample_hurdle(h_mrvi_all[idx], np.zeros_like(h_mrvi_all[idx]), phi_mrvi, RNG, K)

# Hurdle-v2
X_h2 = sample_hurdle(h_dir_v2[idx], p_obs_v2[idx], phi_v2, RNG, K)

# Hurdle-v3
X_h3 = sample_hurdle(h_dir_v3[idx], p_obs_v3[idx], phi_v3, RNG, K)

# LTN-v1
X_ltn_v1 = sample_ltn(psi_ltn_v1_arr[idx], LEFT_v1, RIGHT_v1, RNG, K)

X_ltn_v2 = None

# LTN-SGLD (if available)
if ltn_sgld_model is not None:
    X_ltn_sgld = sample_ltn(psi_ltn_sgld_arr[idx], LEFT_sgld, RIGHT_sgld, RNG, K)
else:
    X_ltn_sgld = None

print("Samples generated.")

# CLR transformation (used for classifier and MMD)
def clr(X, eps=1e-8):
    """Centered Log-Ratio transform."""
    geom_mean = np.exp(np.log(X + eps).mean(axis=1, keepdims=True))
    return np.log((X + eps) / geom_mean).astype(np.float32)

# ═══════════════════════════════════════════════════════════════════════════════
# 6. Generative quality metrics
# ═══════════════════════════════════════════════════════════════════════════════

def compute_metrics(X_real, X_gen, name):
    """Compute Shannon entropy, richness, zero fraction, per-taxon mean."""
    from scipy.stats import entropy as scipy_entropy

    results = {"Model": [name], "n_samples": [len(X_gen)]}

    # Shannon entropy
    H_real = [scipy_entropy(x[x > 0] / x.sum()) for x in X_real]
    H_gen  = [scipy_entropy(x[x > 0] / x.sum()) if x.sum() > 0 else 0 for x in X_gen]
    ks_h = ks_2samp(H_real, H_gen)[1]
    results["Shannon_H_KS_pval"] = [ks_h]

    # Richness
    R_real = (X_real > 0).sum(axis=1)
    R_gen  = (X_gen > 0).sum(axis=1)
    ks_r = ks_2samp(R_real, R_gen)[1]
    results["Richness_KS_pval"] = [ks_r]

    # Zero fraction
    Z_real = (X_real == 0).mean(axis=1)
    Z_gen  = (X_gen == 0).mean(axis=1)
    ks_z = ks_2samp(Z_real, Z_gen)[1]
    results["Zero_frac_KS_pval"] = [ks_z]

    # Per-taxon mean (log scale)
    mu_real = np.log(X_real.mean(axis=0) + 1e-8)
    mu_gen  = np.log(X_gen.mean(axis=0) + 1e-8)
    r_mu, _ = pearsonr(mu_real, mu_gen)
    rmse_mu = np.sqrt(((mu_real - mu_gen)**2).mean())
    results["Taxon_mean_r"] = [r_mu]
    results["Taxon_mean_RMSE"] = [rmse_mu]

    return pd.DataFrame(results)

metrics_list = [
    compute_metrics(X_real, X_mrvi, "MrVI"),
    compute_metrics(X_real, X_h2, "Hurdle-v2"),
    compute_metrics(X_real, X_h3, "Hurdle-v3"),
    compute_metrics(X_real, X_ltn_v1, "LTN-v1"),
]
if X_ltn_v2 is not None:
    metrics_list.append(compute_metrics(X_real, X_ltn_v2, "LTN-v2"))
if X_ltn_sgld is not None:
    metrics_list.append(compute_metrics(X_real, X_ltn_sgld, "LTN-SGLD"))

metrics_df = pd.concat(metrics_list, ignore_index=True)
metrics_df.to_csv(OUT_DIR / "generative_quality_metrics.csv", index=False)
print("Generative quality metrics:")
print(metrics_df)

# ═══════════════════════════════════════════════════════════════════════════════
# 7. Generative quality plot
# ═══════════════════════════════════════════════════════════════════════════════

fig, axes = plt.subplots(2, 3, figsize=(14, 8))
fig.suptitle(f"Generative Quality\n{PARAM_STR}", fontsize=10)

def plot_kde(ax, data_real, data_gen, title, color_gen):
    from scipy.stats import gaussian_kde
    ax.hist(data_real, bins=30, alpha=0.5, label="Real", color="purple", density=True)
    x_range = np.linspace(min(data_real.min(), data_gen.min()),
                          max(data_real.max(), data_gen.max()), 100)
    try:
        kde = gaussian_kde(data_gen)
        ax.plot(x_range, kde(x_range), color=color_gen, linewidth=2, label="Generated")
    except:
        pass
    ax.set_title(title)
    ax.legend()
    ax.set_ylabel("Density")

# Shannon entropy
plot_kde(axes[0, 0],
         np.array([scipy_entropy(x[x > 0] / x.sum()) for x in X_real]),
         np.array([scipy_entropy(x[x > 0] / x.sum()) if x.sum() > 0 else 0 for x in X_mrvi]),
         "Shannon Entropy (MrVI)", "#1f77b4")

# Richness
R_real = (X_real > 0).sum(axis=1)
R_mrvi = (X_mrvi > 0).sum(axis=1)
plot_kde(axes[0, 1], R_real, R_mrvi, "Richness (MrVI)", "#1f77b4")

# Zero fraction
Z_real = (X_real == 0).mean(axis=1)
Z_mrvi = (X_mrvi == 0).mean(axis=1)
plot_kde(axes[0, 2], Z_real, Z_mrvi, "Zero Fraction (MrVI)", "#1f77b4")

# Per-taxon mean
mu_real = np.log(X_real.mean(axis=0) + 1e-8)
mu_mrvi = np.log(X_mrvi.mean(axis=0) + 1e-8)
axes[1, 0].scatter(mu_real, mu_mrvi, alpha=0.5, color="#1f77b4")
axes[1, 0].plot([mu_real.min(), mu_real.max()], [mu_real.min(), mu_real.max()], 'k--')
axes[1, 0].set_xlabel("Real (log scale)")
axes[1, 0].set_ylabel("MrVI (log scale)")
axes[1, 0].set_title("Per-taxon mean")

# Bray-Curtis ECDF (real vs real, real vs generated, generated vs generated)
from scipy.spatial.distance import pdist, squareform
bc_real_real = pdist(X_real, metric='braycurtis')
bc_real_gen  = np.array([1 - 2*np.dot(X_real[i], X_mrvi[j]) / (X_real[i].sum() + X_mrvi[j].sum())
                         for i in range(len(X_real)) for j in range(len(X_mrvi))])
bc_gen_gen   = pdist(X_mrvi, metric='braycurtis')

axes[1, 1].hist([bc_real_real, bc_real_gen, bc_gen_gen], bins=30, label=['real-real', 'real-gen', 'gen-gen'],
               alpha=0.6, color=['purple', '#1f77b4', 'orange'])
axes[1, 1].set_title("Bray-Curtis distances (MrVI)")
axes[1, 1].legend()

axes[1, 2].axis('off')
plt.tight_layout()
plt.savefig(OUT_DIR / "generative_quality.png", dpi=150, bbox_inches='tight')
print("Saved: generative_quality.png")
plt.close()

# ═══════════════════════════════════════════════════════════════════════════════
# 7. Disease classifier (C2ST)
# ═══════════════════════════════════════════════════════════════════════════════

all_diseases = disease_labels
CLR_all_real = clr(abund_s)

# Filter to diseases with >= 30 samples
dc_all = pd.Series(all_diseases).value_counts()
keep_diseases = dc_all[dc_all >= 30].index.tolist()
mask_cls = np.isin(all_diseases, keep_diseases)

X_cls = CLR_all_real[mask_cls]
y_str = all_diseases[mask_cls]
classes = sorted(keep_diseases)
cls2idx = {c: i for i, c in enumerate(classes)}
y_cls = np.array([cls2idx[c] for c in y_str], dtype=np.int64)
n_cls = len(classes)
print(f"\nClassifier: {n_cls} diseases, {X_cls.shape[0]} samples")

X_tr, X_te, y_tr, y_te = train_test_split(
    X_cls, y_cls, test_size=0.2, random_state=42, stratify=y_cls)

class MLP(nn.Module):
    def __init__(self, d, n):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, n),
        )
    def forward(self, x): return self.net(x)

clf = MLP(K, n_cls)
opt = torch.optim.Adam(clf.parameters(), lr=1e-3, weight_decay=1e-4)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=300, eta_min=1e-5)

X_tr_t = torch.tensor(X_tr)
y_tr_t = torch.tensor(y_tr)
X_te_t = torch.tensor(X_te)

print("Training disease classifier …")
for epoch in range(300):
    clf.train()
    perm = torch.randperm(len(X_tr_t))
    for i in range(0, len(X_tr_t), 256):
        bi = perm[i:i+256]
        loss = F.cross_entropy(clf(X_tr_t[bi]), y_tr_t[bi])
        opt.zero_grad(); loss.backward(); opt.step()
    sch.step()
    if (epoch+1) % 100 == 0:
        clf.eval()
        with torch.no_grad():
            acc = (clf(X_te_t).argmax(1) == torch.tensor(y_te)).float().mean()
        print(f"  Epoch {epoch+1:3d}: test acc = {acc:.3f}")

clf.eval()
with torch.no_grad():
    real_preds = clf(X_te_t).argmax(1).numpy()
real_acc = accuracy_score(y_te, real_preds)
print(f"  Real held-out acc: {real_acc:.3f}")

# Evaluate on generated samples
CLR_gen = {
    "MrVI": clr(X_mrvi),
    "Hurdle-v2": clr(X_h2),
    "Hurdle-v3": clr(X_h3),
    "LTN": clr(X_ltn_v1)
}

mask_gen_cls = np.isin(d_gen, keep_diseases)
y_gen_true = np.array([cls2idx[c] for c in d_gen[mask_gen_cls]], dtype=np.int64)
gen_accs = {}
for name, Cg in CLR_gen.items():
    X_g = torch.tensor(Cg[mask_gen_cls])
    with torch.no_grad():
        preds = clf(X_g).argmax(1).numpy()
    gen_accs[name] = accuracy_score(y_gen_true, preds)
    print(f"  {name:<12}: generated acc = {gen_accs[name]:.3f}")

# Plot classifier accuracy
fig, ax = plt.subplots(figsize=(9, 5))
model_names = list(CLR_gen.keys())
colors_clf = [MODEL_COLORS.get(n, "#999999") for n in model_names]
all_accs = {"Real\n(held-out)": real_acc, **{n: gen_accs[n] for n in model_names}}
bar_cols = ["#555555"] + colors_clf
bars = ax.bar(list(all_accs.keys()), list(all_accs.values()), color=bar_cols, alpha=0.85)
ax.bar_label(bars, fmt="%.3f", fontsize=10)
ax.axhline(1/n_cls, color="red", ls="--", lw=1.2, alpha=0.7,
           label=f"Chance (1/{n_cls} = {1/n_cls:.3f})")
ax.set_ylim(0, 1.05)
ax.set_title(f"Disease classifier accuracy  ·  {RUN_TS}\n"
             f"MLP · {n_cls} diseases · higher = generated preserves disease signal\n"
             f"{PARAM_STR}",
             fontsize=8, fontweight="bold")
ax.set_ylabel("Accuracy")
ax.legend(fontsize=9)
ax.spines[["top","right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT_DIR / "classifier_accuracy.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Saved: classifier_accuracy.png")

# ═══════════════════════════════════════════════════════════════════════════════
# 8. MMD evaluation (conditional on disease)
# ═══════════════════════════════════════════════════════════════════════════════

from scipy.spatial.distance import cdist

N_MMD = 500  # Subsample for MMD computation (matches mmd_disease_eval.py)

def mmd_sq(X, Y):
    """Unbiased MMD² estimator with subsampling."""
    n, m = len(X), len(Y)
    if n == 0 or m == 0:
        return np.nan
    # Subsample to N_MMD (matching original script)
    n_use = min(N_MMD, n, m)
    r_idx = RNG.choice(n, n_use, replace=False)
    g_idx = RNG.choice(m, n_use, replace=False)
    X_sub = X[r_idx]
    Y_sub = Y[g_idx]
    # Gram matrices
    K_XX = 1.0 / (1.0 + cdist(X_sub, X_sub, metric='euclidean'))
    K_YY = 1.0 / (1.0 + cdist(Y_sub, Y_sub, metric='euclidean'))
    K_XY = 1.0 / (1.0 + cdist(X_sub, Y_sub, metric='euclidean'))
    mmd2 = (K_XX.sum() / (n_use * (n_use - 1)) - 2 * K_XY.mean() + K_YY.sum() / (n_use * (n_use - 1)))
    return max(0, mmd2)

X_real_clr = clr(X_real)
X_mrvi_clr = clr(X_mrvi)
X_h2_clr = clr(X_h2)
X_h3_clr = clr(X_h3)
X_ltn_v1_clr = clr(X_ltn_v1)

mmd_results = {
    "Model": ["MrVI", "Hurdle-v2", "Hurdle-v3", "LTN"],
    "MMD²_unconditional": [
        mmd_sq(X_real_clr, X_mrvi_clr),
        mmd_sq(X_real_clr, X_h2_clr),
        mmd_sq(X_real_clr, X_h3_clr),
        mmd_sq(X_real_clr, X_ltn_v1_clr),
    ]
}

# ═══════════════════════════════════════════════════════════════════════════════
# 8. Conditional MMD (per disease)
# ═══════════════════════════════════════════════════════════════════════════════

print("\nComputing conditional MMD² (per disease)...")
# Get disease labels for the shared samples
eval_diseases = np.unique(disease_labels)
cond_mmd = {}

for model_name, X_gen_clr in [
    ("MrVI", X_mrvi_clr), ("Hurdle-v2", X_h2_clr), ("Hurdle-v3", X_h3_clr),
    ("LTN", X_ltn_v1_clr)
]:
    if X_gen_clr is None:
        continue
    cond_mmd[model_name] = {}
    for disease in eval_diseases:
        mask = (disease_labels[idx] == disease)
        if mask.sum() < 10:  # Skip diseases with too few samples
            continue
        X_real_d = X_real_clr[mask]
        X_gen_d = X_gen_clr[mask]
        cond_mmd[model_name][disease] = mmd_sq(X_real_d, X_gen_d)

mmd_df = pd.DataFrame(mmd_results)
mmd_df.to_csv(OUT_DIR / "mmd_results.csv", index=False)
print("Unconditional MMD results:")
print(mmd_df)

# ═══════════════════════════════════════════════════════════════════════════════
# 9. Exact Plots from Original Scripts
# ═══════════════════════════════════════════════════════════════════════════════

print("\nGenerating plots...")

# ─ MMD Summary (Unconditional + Conditional) ──────────────────────────────────
model_names_mmd = list(cond_mmd.keys())
colors_mmd = [MODEL_COLORS.get(n, "#999999") for n in model_names_mmd]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle(f"MMD² in CLR space  ·  {RUN_TS}\n{PARAM_STR}", fontsize=10, fontweight="bold")

ax = axes[0]
uncond_vals = [mmd_df[mmd_df['Model'] == n]['MMD²_unconditional'].values[0] if n in mmd_df['Model'].values else np.nan
               for n in model_names_mmd]
bars = ax.bar(model_names_mmd, uncond_vals, color=colors_mmd, alpha=0.85)
ax.bar_label(bars, fmt="%.5f", fontsize=9)
ax.set_title("Unconditional MMD²\n(lower = better)", fontsize=10, fontweight="bold")
ax.set_ylabel("MMD²")
ax.spines[["top", "right"]].set_visible(False)

ax = axes[1]
mean_cond = {n: np.nanmean(list(cond_mmd[n].values())) for n in model_names_mmd}
bars = ax.bar(model_names_mmd, [mean_cond[n] for n in model_names_mmd], color=colors_mmd, alpha=0.85)
ax.bar_label(bars, fmt="%.5f", fontsize=9)
ax.set_title("Mean conditional MMD² (across diseases)\n(lower = better)", fontsize=10, fontweight="bold")
ax.set_ylabel("MMD²")
ax.spines[["top", "right"]].set_visible(False)

fig.tight_layout()
fig.savefig(OUT_DIR / "mmd_summary.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved: mmd_summary.png")

# ─ Per-disease heatmap ─────────────────────────────────────────────────────────
top_diseases = list(eval_diseases)[:15]  # Top 15 diseases
heat = np.array([[cond_mmd[n].get(d, np.nan) for n in model_names_mmd] for d in top_diseases])

fig, ax = plt.subplots(figsize=(10, max(4, len(top_diseases) * 0.5 + 1)))
im = ax.imshow(heat, aspect="auto", cmap="YlOrRd")
ax.set_xticks(range(len(model_names_mmd))); ax.set_xticklabels(model_names_mmd, fontsize=10)
ax.set_yticks(range(len(top_diseases))); ax.set_yticklabels(top_diseases, fontsize=9)
ax.set_title(f"Conditional MMD² per disease  ({RUN_TS})\ndark = worse", fontsize=11, fontweight="bold")
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
vmax = np.nanmax(heat)
for i in range(len(top_diseases)):
    for j in range(len(model_names_mmd)):
        v = heat[i, j]
        if not np.isnan(v):
            ax.text(j, i, f"{v:.4f}", ha="center", va="center", fontsize=7,
                   color="white" if v > 0.7 * vmax else "black")
fig.tight_layout()
fig.savefig(OUT_DIR / "mmd_heatmap.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved: mmd_heatmap.png")

# ─ EXACT CODE FROM evaluate_generative_quality.py ─────────────────────────────

# Build KDE function
def kde_panel(ax, data_dict, xlabel, title, xlog=False):
    processed = {}
    for name, vals in data_dict.items():
        v = np.log10(vals + 1e-9) if xlog else vals
        processed[name] = v[np.isfinite(v)]
    all_finite = [v for v in processed.values() if len(v) > 0]
    if not all_finite:
        return
    g_min = min(v.min() for v in all_finite)
    g_max = max(v.max() for v in all_finite)
    pad = max((g_max - g_min) * 0.04, 0.02)
    xs = np.linspace(g_min - pad, g_max + pad, 400)
    peak_densities = []
    for name, v in processed.items():
        if len(v) == 0:
            continue
        n_unique = len(np.unique(v))
        if n_unique < 2:
            ax.axvline(v[0], color=MODEL_COLORS.get(name, "#999999"), lw=1.8, label=name, alpha=0.85)
            continue
        kde = gaussian_kde(v, bw_method="scott")
        ys = kde(xs)
        peak_densities.append(ys.max())
        ax.plot(xs, ys, color=MODEL_COLORS.get(name, "#999999"), lw=1.8, label=name)
    if len(peak_densities) >= 2:
        sorted_peaks = sorted(peak_densities)
        cap = sorted_peaks[-2] * 1.4
        ax.set_ylim(bottom=0, top=cap)
    elif peak_densities:
        ax.set_ylim(bottom=0)
    xlabel_str = f"log₁₀({xlabel})" if xlog else xlabel
    ax.set_xlabel(xlabel_str, fontsize=8)
    ax.set_ylabel("Density", fontsize=8)
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=5)
    ax.tick_params(labelsize=8)
    ax.spines[["top","right"]].set_visible(False)

# Compute diversity metrics
s_real = np.array([scipy_entropy(x[x > 0]) for x in X_real])
r_real = (X_real > 0).sum(axis=1).astype(float)
z_real = (X_real == 0).mean(axis=1)
mean_real = X_real.mean(0)

metrics_by_model = {}
for model_name, X_gen in [("MrVI", X_mrvi), ("Hurdle-v2", X_h2), ("Hurdle-v3", X_h3),
                           ("LTN", X_ltn_v1)]:
    if X_gen is None:
        continue
    s_gen = np.array([scipy_entropy(x[x > 0]) for x in X_gen])
    r_gen = (X_gen > 0).sum(axis=1).astype(float)
    z_gen = (X_gen == 0).mean(axis=1)
    metrics_by_model[model_name] = (s_gen, r_gen, z_gen)

# Create main plot
n_cols = 6
fig, axes = plt.subplots(2, n_cols, figsize=(40, 12))
fig.patch.set_facecolor("#f7f7f7")
fig.subplots_adjust(hspace=0.38, wspace=0.28, left=0.03, right=0.99, top=0.91, bottom=0.07)

_model_line = "MrVI · Hurdle-v2 · Hurdle-v3 · LTN"
fig.suptitle(f"Posterior predictive check  ·  {RUN_TS}\n{_model_line}\n{PARAM_STR}",
            fontsize=9, fontweight="bold", y=0.985)

# Row 0: KDE panels
kde_panel(axes[0,0], {"Real": s_real, **{k: v[0] for k,v in metrics_by_model.items()}},
         "Shannon entropy", "Shannon α-diversity")
axes[0,0].legend(fontsize=7.5, framealpha=0.6)

kde_panel(axes[0,1], {"Real": r_real, **{k: v[1] for k,v in metrics_by_model.items()}},
         "Observed richness", "Observed richness")

kde_panel(axes[0,2], {"Real": z_real, **{k: v[2] for k,v in metrics_by_model.items()}},
         "Zero fraction", "Per-sample zero fraction")

# Bray-Curtis ECDF
from scipy.spatial.distance import pdist
bc_rr = pdist(X_real, metric='braycurtis')
ax_bc = axes[0,3]
_bc_entries = [("Real–Real", bc_rr, "#9467bd", "-")]
for model_name, X_gen in [("MrVI", X_mrvi), ("Hurdle-v2", X_h2), ("Hurdle-v3", X_h3),
                           ("LTN", X_ltn_v1)]:
    if X_gen is None:
        continue
    bc_gen_gen = pdist(X_gen, metric='braycurtis')
    _bc_entries.append((f"Real–{model_name}", bc_gen_gen, MODEL_COLORS.get(model_name, "#999999"), "--"))
for label, vals, color, ls in _bc_entries:
    xs = np.sort(vals)
    ys = np.arange(1, len(xs)+1) / len(xs)
    is_cross = label.startswith("Real–") and "–Real" not in label
    lw = 1.8 if is_cross else 0.75
    alpha = 0.9 if is_cross else 0.45
    ax_bc.plot(xs, ys, color=color, ls=ls, lw=lw, label=label, alpha=alpha)
ax_bc.set_xlabel("Bray-Curtis dissimilarity", fontsize=8)
ax_bc.set_ylabel("ECDF", fontsize=8)
ax_bc.set_title("Bray-Curtis ECDF", fontsize=10.5, fontweight="bold", pad=5)
ax_bc.tick_params(labelsize=8)
ax_bc.spines[["top","right"]].set_visible(False)
ax_bc.legend(fontsize=6, framealpha=0.6, loc="upper left")

# Row 1: per-taxon scatter
eps = 1e-7
def taxon_scatter(ax, real, gen, model_name, color):
    xr = np.log10(real + eps)
    xg = np.log10(gen + eps)
    r, _ = pearsonr(xr, xg)
    rmse = np.sqrt(np.mean((xr - xg)**2))
    ax.scatter(xr, xg, s=14, alpha=0.7, color=color, linewidths=0, rasterized=True)
    lims = [min(xr.min(), xg.min()) - 0.2, max(xr.max(), xg.max()) + 0.2]
    ax.plot(lims, lims, "k--", lw=0.8, alpha=0.5)
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel("Real mean (log₁₀)", fontsize=8)
    ax.set_ylabel("Generated mean (log₁₀)", fontsize=8)
    ax.set_title(f"{model_name}\nr={r:.3f}  RMSE={rmse:.3f}", fontsize=10.5, fontweight="bold", pad=5)
    ax.tick_params(labelsize=8)
    ax.spines[["top","right"]].set_visible(False)

taxon_scatter(axes[1,0], mean_real, X_mrvi.mean(0), "MrVI", MODEL_COLORS["MrVI"])
taxon_scatter(axes[1,1], mean_real, X_h2.mean(0), "Hurdle-v2", MODEL_COLORS["Hurdle-v2"])
taxon_scatter(axes[1,2], mean_real, X_h3.mean(0), "Hurdle-v3", MODEL_COLORS["Hurdle-v3"])
taxon_scatter(axes[1,3], mean_real, X_ltn_v1.mean(0), "LTN", MODEL_COLORS["LTN-v1"])
axes[1,4].axis("off")
axes[1,5].axis("off")

# Summary table
ax_tbl = axes[0,4]
ax_tbl.axis("off")
axes[0,5].axis("off")
rows_tbl = []
for model_name, X_gen in [("MrVI", X_mrvi), ("Hurdle-v2", X_h2), ("Hurdle-v3", X_h3),
                           ("LTN", X_ltn_v1)]:
    if X_gen is None:
        continue
    s_gen, r_gen, z_gen = metrics_by_model.get(model_name, (None, None, None))
    if s_gen is None:
        continue
    ks_s = ks_2samp(s_real, s_gen).statistic
    ks_r = ks_2samp(r_real, r_gen).statistic
    ks_z = ks_2samp(z_real, z_gen).statistic
    r_t, _ = pearsonr(np.log10(mean_real + eps), np.log10(X_gen.mean(0) + eps))
    rmse_t = np.sqrt(np.mean((np.log10(mean_real + eps) - np.log10(X_gen.mean(0) + eps))**2))
    rows_tbl.append([model_name, f"{ks_s:.3f}", f"{ks_r:.3f}", f"{ks_z:.3f}", f"{r_t:.3f}", f"{rmse_t:.3f}"])

col_labels = ["Model", "KS Shannon↓", "KS Richness↓", "KS ZeroFrac↓", "Taxon r↑", "Taxon RMSE↓"]
tbl = ax_tbl.table(cellText=rows_tbl, colLabels=col_labels, cellLoc="center", loc="center")
tbl.auto_set_font_size(False)
tbl.set_fontsize(8)
tbl.scale(1.0, 1.6)

best_fn = {1: min, 2: min, 3: min, 4: max, 5: min}
for col_j, fn in best_fn.items():
    vals = [float(rows_tbl[r][col_j]) for r in range(len(rows_tbl))]
    if vals:
        best = fn(vals)
        for r in range(len(rows_tbl)):
            if float(rows_tbl[r][col_j]) == best:
                tbl[(r+1, col_j)].set_facecolor("#c8f7c5")

ax_tbl.set_title("Summary  (green = best per metric)", fontsize=10.5, fontweight="bold", pad=5)

fig.savefig(OUT_DIR / "generative_quality.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved: generative_quality.png")


print(f"\nAll evaluations complete. Results saved to {OUT_DIR}/")
