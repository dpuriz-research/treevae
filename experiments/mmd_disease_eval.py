"""
mmd_disease_eval.py
Conditional generation assessment for all 7 MrVI variants:
  MrVI  ·  Hurdle-v2  ·  Hurdle-v3  ·  LTN-v1  ·  LTN-v2  ·  LTN-SGLD

Note: Updated to use new directory structure:
      mrvi_ltn_v1_output, mrvi_ltn_v2_output, mrvi_ltn_sgld_output

Metrics
-------
  1. MMD² in CLR space — unconditional + conditional on disease label
  2. Neural-network disease classifier C2ST
  3. UMAP overlays (real vs generated, unconditional + per top-5 disease)

Outputs
-------
  mmd_eval_output/<YYYY-MM-DD_HHMMSS>/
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
import umap as umap_lib
from scipy.special import expit as sigmoid
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

sys.path.insert(0, ".")

RUN_TS  = datetime.now().strftime("%Y-%m-%d_%H%M%S")
OUT_DIR = Path("mmd_eval_output") / RUN_TS
OUT_DIR.mkdir(parents=True, exist_ok=True)
print(f"Output directory: {OUT_DIR}")

RNG     = np.random.default_rng(42)
N_GEN   = 3000
BATCH   = 512
N_READS = 10_000   # multinomial sequencing-depth simulation for all models

MODEL_COLORS = {
    "Real":       "#9467bd",
    "MrVI":       "#1f77b4",
    "Hurdle-v2":  "#ff7f0e",
    "Hurdle-v3":  "#2ca02c",
    "MrVI-LTN":   "#d62728",
    "LTN-SGLD":   "#8c564b",   # brown
}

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

# Load real data using the same taxa universe used to train all models
_tree_universe = get_tree_taxa("metaphlan_tree.nwk")
pp    = load_and_preprocess("curatedMetagenomicData_output", top_n=100, rand_n=0,
                             taxa_universe=_tree_universe)
meta  = pp["metadata"]
abund = (pd.read_parquet("curatedMetagenomicData_output/relative_abundance.parquet")
           .set_index("sample_id")
           .loc[meta.index])

# MrVI
z_mrvi = pd.read_parquet("mrvi_output/z_latents.parquet").set_index("sample_id")

# Hurdle-v2
z_h2    = pd.read_parquet("mrvi_hurdle_v2_output/z_latents.parquet").set_index("sample_id")
h_dir_v2 = pd.read_parquet("mrvi_hurdle_v2_output/h_dirichlet_mean.parquet").set_index("sample_id")
p_obs_v2 = pd.read_parquet("mrvi_hurdle_v2_output/p_obs.parquet").set_index("sample_id")

# Hurdle-v3
z_h3    = pd.read_parquet("mrvi_hurdle_v3_output/z_latents.parquet").set_index("sample_id")
h_dir_v3 = pd.read_parquet("mrvi_hurdle_v3_output/h_dirichlet_mean.parquet").set_index("sample_id")
p_obs_v3 = pd.read_parquet("mrvi_hurdle_v3_output/p_obs.parquet").set_index("sample_id")

# V1 always; V2 and SGLD when their outputs exist
_LTN_V2_DIR = Path("mrvi_ltn_v2_output")
_LTN_SGLD_DIR = Path("mrvi_ltn_sgld_output")
_HAS_V2     = (_LTN_V2_DIR / "model.pt").exists()
_HAS_SGLD   = (_LTN_SGLD_DIR / "model.pt").exists()
print(f"LTN V1: mrvi_ltn_v1_output/  |  V2: {'found' if _HAS_V2 else 'not found'}  |  SGLD: {'found' if _HAS_SGLD else 'not found'}")

z_ltn   = pd.read_parquet("mrvi_ltn_v1_output/z_latents.parquet")
psi_all = pd.read_parquet("mrvi_ltn_v1_output/psi_means.parquet")
_z_ltn2 = (pd.read_parquet(_LTN_V2_DIR / "z_latents.parquet")
           if (_LTN_V2_DIR / "z_latents.parquet").exists() else None)
_z_ltn_sgld = (pd.read_parquet(_LTN_SGLD_DIR / "z_latents.parquet")
               if (_LTN_SGLD_DIR / "z_latents.parquet").exists() else None)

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
s_n_all  = meta_s["sample_idx"].values.astype(np.int64)
disease_labels = meta_s["sample_label"].values  # string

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

def _load_ltn(ckpt_dir):
    ckpt_dir = Path(ckpt_dir)
    pt   = torch.load(ckpt_dir / "model.pt", map_location="cpu", weights_only=False)
    cfg  = pt["config"]
    lt   = pt["model_state"]["left_mask"]
    par  = pt["model_state"]["parent_mask"]
    mdl  = MrVILTN(
        K=cfg["K"], n_nodes=cfg["n_nodes"], left_mask=lt, parent_mask=par,
        L=cfg["L"], L_u=cfg["L_u"],
        n_samples=cfg["n_samples"], n_batches=cfg["n_batches"],
        n_age_cats=cfg["n_age_cats"],
        hidden_dim=cfg["hidden_dim"], emb_dim=cfg["emb_dim"],
        n_heads=cfg["n_heads"], ltn_rank=cfg["ltn_rank"],
        use_mog_prior=cfg["use_mog_prior"],
    )
    mdl.load_state_dict(pt["model_state"])
    mdl.eval()
    taxa  = open(ckpt_dir / "taxa_used.txt").read().splitlines()
    t_idx = {t: i for i, t in enumerate(taxa)}
    cols  = [t_idx[t] for t in SHARED if t in t_idx]
    L_mat = lt.numpy().astype(np.float32)[:, cols]
    R_mat = (par - lt).numpy().astype(np.float32)[:, cols]
    h_df  = pd.read_parquet(ckpt_dir / "h_latents.parquet")
    meta  = pd.read_parquet(ckpt_dir / "metadata.parquet")
    chain = pt.get("decoder_chain", None)
    return mdl, L_mat, R_mat, h_df, meta, chain

print("Loading MrVI-LTN V1 (point estimate) …")
ltn_model, LEFT_shared, RIGHT_shared, h_ltn_df, ltn_meta, _ = \
    _load_ltn("mrvi_ltn_v1_output")

if _HAS_V2:
    print("Loading MrVI-LTN V2 (sample-specific covariance) …")
    ltn_model2, LEFT_shared2, RIGHT_shared2, h_ltn_df2, ltn_meta2, _ = \
        _load_ltn(_LTN_V2_DIR)

if _HAS_SGLD:
    print("Loading LTN-SGLD (SGLD ensemble on v1) …")
    ltn_model_sgld, LEFT_sgld, RIGHT_sgld, h_ltn_sgld_df, ltn_meta_sgld, _DECODER_CHAIN = \
        _load_ltn(_LTN_SGLD_DIR)
    print(f"  SGLD chain: {len(_DECODER_CHAIN)} decoder samples")

# ═══════════════════════════════════════════════════════════════════════════════
# 4. Load MrVI decoder and compute h_n for all samples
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

# ── Build human-readable parameter annotation ─────────────────────────────────
_cfg      = pt_mrvi["config"]
_prior    = (_ARGS.prior.replace("gaussian","Isotropic Gaussian").replace("mog","MoG")
             if _ARGS.prior else _cfg.get("prior_type", "unknown"))
_L, _Lu   = _cfg.get("L", 8), _cfg.get("L_u", 4)
_hd       = _cfg.get("hidden_dim", 32)
_ep       = pt_mrvi.get("n_epochs", 200)
_lr       = pt_mrvi.get("lr", 2e-3)
_bs       = pt_mrvi.get("batch_size", 256)

# LTN meta (no phi)
_ltn_meta = {}
try:
    _ltn_meta = json.loads(Path("mrvi_ltn_output/train_meta.json").read_text())
except FileNotFoundError:
    pass

PARAM_STR = (f"Prior: {_prior}  |  L={_L}, L_u={_Lu}, hidden={_hd}  |  "
             f"φ_mrvi={phi_mrvi:.0f}, φ_v2={phi_v2:.0f}, φ_v3={phi_v3:.0f}  |  "
             f"n_taxa={K}, n_obs={len(shared_ids)}  |  "
             f"epochs={_ep}, lr={_lr}, batch={_bs}")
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
h_mrvi_all = h_mrvi_all / h_mrvi_all.sum(axis=1, keepdims=True).clip(min=1e-9)

# ═══════════════════════════════════════════════════════════════════════════════
# 5. Sample from each model's posterior predictive
# ═══════════════════════════════════════════════════════════════════════════════

idx   = np.sort(RNG.choice(len(shared_ids), N_GEN, replace=False))
X_real = abund_s[idx]
d_gen  = disease_labels[idx]

def sample_hurdle(h_norm, p_obs, phi, rng, K):
    N = len(h_norm)
    X = np.zeros((N, K), dtype=np.float32)
    for i in range(N):
        presence = rng.binomial(1, p_obs[i].clip(0, 1))
        if presence.sum() == 0:
            presence[rng.integers(0, K)] = 1
        alpha_i  = (h_norm[i] * presence * phi).clip(min=1e-6)
        pi_full  = rng.dirichlet(alpha_i.astype(np.float64)) * presence
        total    = pi_full.sum()
        pi_full  = pi_full / total if total > 1e-9 else pi_full
        counts   = rng.multinomial(N_READS, pi_full.astype(np.float64))
        X[i]     = counts.astype(np.float32) / N_READS
    return X

print("Sampling MrVI …")
alpha_mrvi = (h_mrvi_all[idx] * phi_mrvi).astype(np.float64) + 1e-4
pi_mrvi    = np.array([RNG.dirichlet(a) for a in alpha_mrvi])
X_mrvi     = (np.array([RNG.multinomial(N_READS, pi_mrvi[i])
                         for i in range(N_GEN)], dtype=np.float32) / N_READS)

print("Sampling Hurdle-v2 …")
h_v2 = h_dir_v2[idx] / h_dir_v2[idx].sum(axis=1, keepdims=True).clip(min=1e-9)
X_h2 = sample_hurdle(h_v2, p_obs_v2[idx], phi_v2, RNG, K)

print("Sampling Hurdle-v3 …")
h_v3 = h_dir_v3[idx] / h_dir_v3[idx].sum(axis=1, keepdims=True).clip(min=1e-9)
X_h3 = sample_hurdle(h_v3, p_obs_v3[idx], phi_v3, RNG, K)

print("Sampling LTN V1 (point estimate) …")
h_sub = torch.tensor(h_ltn_df.loc[shared_ids[idx]].values, dtype=torch.float32)
b_sub = torch.tensor(ltn_meta.loc[shared_ids[idx], "batch_idx"].values, dtype=torch.long)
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
    print("Sampling LTN V2 (SGLD ensemble) …")
    from mrvi_ltn.sgld import ensemble_leaf_probs
    h_sub2 = torch.tensor(h_ltn_df2.loc[shared_ids[idx]].values, dtype=torch.float32)
    b_sub2 = torch.tensor(ltn_meta2.loc[shared_ids[idx], "batch_idx"].values, dtype=torch.long)
    X_ltn2 = ensemble_leaf_probs(
        ltn_model2, _DECODER_CHAIN,
        h_sub2, b_sub2,
        left_mat=LEFT_shared2, right_mat=RIGHT_shared2,
        n_reads=N_READS, rng=RNG,
    )

MODELS = {
    "MrVI":      X_mrvi,
    "Hurdle-v2": X_h2,
    "Hurdle-v3": X_h3,
    "MrVI-LTN":  X_ltn,
}
if _HAS_V2:
    MODELS["LTN-SGLD"] = X_ltn2

# ═══════════════════════════════════════════════════════════════════════════════
# 6. CLR transform
# ═══════════════════════════════════════════════════════════════════════════════

def clr(X, eps=0.5):
    lx = np.log(X + eps)
    return (lx - lx.mean(axis=1, keepdims=True)).astype(np.float32)

CLR_real = clr(X_real)
CLR_gen  = {name: clr(X) for name, X in MODELS.items()}

# ═══════════════════════════════════════════════════════════════════════════════
# 7. MMD² (RBF kernel, median-heuristic sigma)
# ═══════════════════════════════════════════════════════════════════════════════

def median_sigma(X, n=500):
    sub = X[RNG.choice(len(X), min(n, len(X)), replace=False)]
    d2  = np.sum((sub[:, None] - sub[None]) ** 2, axis=-1)
    return float(np.sqrt(np.median(d2[d2 > 0])))

def mmd_rbf(X, Y, sigma):
    def k(A, B):
        d2 = np.sum((A[:, None] - B[None]) ** 2, axis=-1)
        return np.exp(-d2 / (2 * sigma**2))
    n, m = len(X), len(Y)
    kxx  = k(X, X); np.fill_diagonal(kxx, 0)
    kyy  = k(Y, Y); np.fill_diagonal(kyy, 0)
    return kxx.sum()/(n*(n-1)) + kyy.sum()/(m*(m-1)) - 2*k(X,Y).mean()

sigma = median_sigma(CLR_real)
print(f"\nMMD sigma (median heuristic): {sigma:.3f}")

N_MMD = 500

print("\nUnconditional MMD²:")
uncond_mmd = {}
r_idx = RNG.choice(N_GEN, N_MMD, replace=False)
for name, Cg in CLR_gen.items():
    g_idx = RNG.choice(N_GEN, N_MMD, replace=False)
    v = mmd_rbf(CLR_real[r_idx], Cg[g_idx], sigma)
    uncond_mmd[name] = v
    print(f"  {name:<12}: {v:.6f}")

MIN_SAMPLES = 30
disease_counts = pd.Series(d_gen).value_counts()
eval_diseases  = disease_counts[disease_counts >= MIN_SAMPLES].index.tolist()
print(f"\nConditional MMD ({len(eval_diseases)} diseases with n≥{MIN_SAMPLES}):")

cond_mmd = {name: {} for name in MODELS}
for disease in eval_diseases:
    mask = d_gen == disease
    r_d  = CLR_real[mask]
    for name, Cg in CLR_gen.items():
        g_d  = Cg[mask]
        n_use = min(len(r_d), len(g_d), 200)
        ri = RNG.choice(len(r_d), n_use, replace=False)
        gi = RNG.choice(len(g_d), n_use, replace=False)
        cond_mmd[name][disease] = mmd_rbf(r_d[ri], g_d[gi], sigma)

# Save MMD table
rows = []
for disease in ["UNCONDITIONAL"] + eval_diseases:
    row = {"disease": disease, "n_samples": (N_GEN if disease == "UNCONDITIONAL"
                                              else int(disease_counts.get(disease, 0)))}
    for name in MODELS:
        row[name] = uncond_mmd[name] if disease == "UNCONDITIONAL" else cond_mmd[name].get(disease, np.nan)
    rows.append(row)

mmd_df = pd.DataFrame(rows)
mmd_df.to_csv(OUT_DIR / "mmd_results.csv", index=False)
print(f"Saved → {OUT_DIR / 'mmd_results.csv'}")

# ── MMD summary bar chart ─────────────────────────────────────────────────────

model_names = list(MODELS.keys())
colors       = [MODEL_COLORS[n] for n in model_names]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle(f"MMD² in CLR space  ·  {RUN_TS}\n{PARAM_STR}", fontsize=10, fontweight="bold")

ax = axes[0]
bars = ax.bar(model_names, [uncond_mmd[n] for n in model_names], color=colors, alpha=0.85)
ax.bar_label(bars, fmt="%.5f", fontsize=9)
ax.set_title("Unconditional MMD²\n(lower = better)", fontsize=10, fontweight="bold")
ax.set_ylabel("MMD²")
ax.spines[["top","right"]].set_visible(False)

ax = axes[1]
mean_cond = {n: np.nanmean(list(cond_mmd[n].values())) for n in MODELS}
bars = ax.bar(model_names, [mean_cond[n] for n in model_names], color=colors, alpha=0.85)
ax.bar_label(bars, fmt="%.5f", fontsize=9)
ax.set_title("Mean conditional MMD² (across diseases)\n(lower = better)", fontsize=10, fontweight="bold")
ax.set_ylabel("MMD²")
ax.spines[["top","right"]].set_visible(False)

fig.tight_layout()
fig.savefig(OUT_DIR / "mmd_summary.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Saved → {OUT_DIR / 'mmd_summary.png'}")

# ── Per-disease heatmap ───────────────────────────────────────────────────────

top15 = eval_diseases[:15]
heat  = np.array([[cond_mmd[n].get(d, np.nan) for n in model_names] for d in top15])

fig, ax = plt.subplots(figsize=(10, max(4, len(top15) * 0.5 + 1)))
im = ax.imshow(heat, aspect="auto", cmap="YlOrRd")
ax.set_xticks(range(len(model_names))); ax.set_xticklabels(model_names, fontsize=10)
ax.set_yticks(range(len(top15)));       ax.set_yticklabels(top15, fontsize=9)
ax.set_title(f"Conditional MMD² per disease  ({RUN_TS})\ndark = worse", fontsize=11, fontweight="bold")
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
vmax = np.nanmax(heat)
for i in range(len(top15)):
    for j in range(len(model_names)):
        v = heat[i, j]
        if not np.isnan(v):
            ax.text(j, i, f"{v:.4f}", ha="center", va="center", fontsize=7,
                    color="white" if v > 0.7 * vmax else "black")
fig.tight_layout()
fig.savefig(OUT_DIR / "mmd_heatmap.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Saved → {OUT_DIR / 'mmd_heatmap.png'}")

# ═══════════════════════════════════════════════════════════════════════════════
# 8. Neural-network disease classifier (C2ST)
# ═══════════════════════════════════════════════════════════════════════════════

all_diseases = disease_labels
CLR_all_real = clr(abund_s)

dc_all       = pd.Series(all_diseases).value_counts()
keep_diseases = dc_all[dc_all >= 30].index.tolist()
mask_cls     = np.isin(all_diseases, keep_diseases)

X_cls   = CLR_all_real[mask_cls]
y_str   = all_diseases[mask_cls]
classes = sorted(keep_diseases)
cls2idx = {c: i for i, c in enumerate(classes)}
y_cls   = np.array([cls2idx[c] for c in y_str], dtype=np.int64)
n_cls   = len(classes)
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

mask_gen_cls = np.isin(d_gen, keep_diseases)
y_gen_true   = np.array([cls2idx[c] for c in d_gen[mask_gen_cls]], dtype=np.int64)
gen_accs     = {}
for name, Cg in CLR_gen.items():
    X_g = torch.tensor(Cg[mask_gen_cls])
    with torch.no_grad():
        preds = clf(X_g).argmax(1).numpy()
    gen_accs[name] = accuracy_score(y_gen_true, preds)
    print(f"  {name:<12}: generated acc = {gen_accs[name]:.3f}")

fig, ax = plt.subplots(figsize=(9, 5))
all_accs  = {"Real\n(held-out)": real_acc, **{n: gen_accs[n] for n in MODELS}}
bar_cols   = ["#555555"] + colors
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
print(f"Saved → {OUT_DIR / 'classifier_accuracy.png'}")

# ═══════════════════════════════════════════════════════════════════════════════
# 9. UMAP — side-by-side panels, no overlay
# ═══════════════════════════════════════════════════════════════════════════════

N_UMAP = 1200
r_u    = np.sort(RNG.choice(N_GEN, min(N_UMAP, N_GEN), replace=False))
n_u    = len(r_u)
d_u    = d_gen[r_u]

# Fit one shared embedding on real + all generated sources
all_CLR = np.concatenate(
    [CLR_real[r_u]] + [CLR_gen[n][r_u] for n in model_names], axis=0)

print("Fitting UMAP …")
reducer = umap_lib.UMAP(n_neighbors=15, min_dist=0.1, random_state=42, verbose=False)
emb     = reducer.fit_transform(all_CLR)

emb_real = emb[:n_u]
emb_gens = {model_names[i]: emb[(i+1)*n_u:(i+2)*n_u] for i in range(len(model_names))}

def _blank_ax(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)

# ── Unconditional UMAP: 2 rows × (1+4) cols ──────────────────────────────────
# Row 0 = Real (one panel per model column, same data — aids row-wise comparison)
# Row 1 = Generated (one panel per model)

ncols = len(model_names) + 1          # col 0 = Real; cols 1..4 = models
fig, axes = plt.subplots(2, ncols, figsize=(4 * ncols, 9))
fig.suptitle(
    f"UMAP: Real (top) vs Generated (bottom)  ·  {RUN_TS}\n"
    f"{PARAM_STR}",
    fontsize=9, fontweight="bold"
)

# Column headers
axes[0, 0].set_title("Real", fontsize=11, fontweight="bold", color=MODEL_COLORS["Real"])
for col_i, name in enumerate(model_names, start=1):
    axes[0, col_i].set_title(name, fontsize=11, fontweight="bold", color=MODEL_COLORS[name])

# Row labels
axes[0, 0].set_ylabel("Real", fontsize=10, fontweight="bold", color=MODEL_COLORS["Real"])
axes[1, 0].set_ylabel("Generated", fontsize=10, fontweight="bold")

# Row 0: Real data in every column (same points, aids side-by-side reading)
for col_i in range(ncols):
    ax = axes[0, col_i]
    ax.scatter(emb_real[:,0], emb_real[:,1], s=4,
               c=MODEL_COLORS["Real"], alpha=0.55, rasterized=True)
    _blank_ax(ax)

# Row 1: Generated data, one model per column; col 0 repeats Real for reference
axes[1, 0].scatter(emb_real[:,0], emb_real[:,1], s=4,
                   c=MODEL_COLORS["Real"], alpha=0.55, rasterized=True)
_blank_ax(axes[1, 0])

for col_i, name in enumerate(model_names, start=1):
    ax = axes[1, col_i]
    ax.scatter(emb_gens[name][:,0], emb_gens[name][:,1], s=4,
               c=MODEL_COLORS[name], alpha=0.6, rasterized=True)
    _blank_ax(ax)

fig.tight_layout()
fig.savefig(OUT_DIR / "umap_unconditional.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Saved → {OUT_DIR / 'umap_unconditional.png'}")

# ── Conditional UMAP: top-5 diseases, rows=disease, cols=Real+models ─────────
# Each panel shows ONLY that source's disease-specific points.
# Light background = full dataset for spatial context.

top5     = disease_counts.head(5).index.tolist()
col_srcs = ["Real"] + model_names           # 5 columns
n_rows   = len(top5)

fig, axes = plt.subplots(n_rows, len(col_srcs),
                         figsize=(4 * len(col_srcs), 4 * n_rows))
fig.suptitle(
    f"Conditional UMAP per disease  ·  {RUN_TS}\n"
    f"{PARAM_STR}",
    fontsize=9, fontweight="bold"
)

for col_i, src in enumerate(col_srcs):
    color = MODEL_COLORS[src]
    axes[0, col_i].set_title(src, fontsize=10, fontweight="bold", color=color)

for row_i, disease in enumerate(top5):
    d_mask = d_u == disease
    axes[row_i, 0].set_ylabel(disease, fontsize=9, fontweight="bold")

    for col_i, src in enumerate(col_srcs):
        ax = axes[row_i, col_i]
        color = MODEL_COLORS[src]

        if src == "Real":
            bg_emb   = emb_real
            fg_emb   = emb_real[d_mask]
        else:
            bg_emb   = emb_gens[src]
            fg_emb   = emb_gens[src][d_mask]

        # Faded background: all samples from this source
        ax.scatter(bg_emb[:,0], bg_emb[:,1], s=2,
                   c=color, alpha=0.12, zorder=1, rasterized=True)
        # Solid foreground: disease-specific samples
        ax.scatter(fg_emb[:,0], fg_emb[:,1], s=9,
                   c=color, alpha=0.80, zorder=2, rasterized=True)
        _blank_ax(ax)

fig.tight_layout()
fig.savefig(OUT_DIR / "umap_conditional.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Saved → {OUT_DIR / 'umap_conditional.png'}")

# ═══════════════════════════════════════════════════════════════════════════════
# Done
# ═══════════════════════════════════════════════════════════════════════════════

print(f"\nAll outputs saved to {OUT_DIR}")
print("  mmd_results.csv")
print("  mmd_summary.png")
print("  mmd_heatmap.png")
print("  classifier_accuracy.png")
print("  umap_unconditional.png")
print("  umap_conditional.png")
