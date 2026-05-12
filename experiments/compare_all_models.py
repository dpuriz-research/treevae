"""
compare_all_models.py
Compare MrVI, MrVI-Hurdle-v2, and MrVI-LTN using standard microbiome
evaluation metrics: Bray-Curtis ordination, Shannon entropy, observed
richness, zero fraction, plus model-specific outputs.

Saves: compare_output/comparison_all_models.png
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize
from pathlib import Path
from scipy.stats import entropy as scipy_entropy
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.linalg import eigh
from sklearn.neighbors import NearestNeighbors
import umap

OUT_DIR = Path("compare_output")
OUT_DIR.mkdir(exist_ok=True)

# ═══════════════════════════════════════════════════════════════════════════════
# 1.  Load outputs
# ═══════════════════════════════════════════════════════════════════════════════

z_mrvi    = pd.read_parquet("mrvi_output/z_latents.parquet").set_index("sample_id")
z_hurdle  = pd.read_parquet("mrvi_hurdle_v2_output/z_latents.parquet").set_index("sample_id")
z_ltn     = pd.read_parquet("mrvi_ltn_output/z_latents.parquet")

p_obs     = pd.read_parquet("mrvi_hurdle_v2_output/p_obs.parquet").set_index("sample_id")
psi       = pd.read_parquet("mrvi_ltn_output/psi_means.parquet")

hist = {
    "MrVI":       pd.read_csv("mrvi_output/training_history.csv"),
    "Hurdle-v2":  pd.read_csv("mrvi_hurdle_v2_output/training_history.csv"),
    "MrVI-LTN":   pd.read_csv("mrvi_ltn_output/training_history.csv"),
}

meta  = pd.read_parquet("curatedMetagenomicData_output/sample_metadata.parquet").set_index("sample_id")
abund = pd.read_parquet("curatedMetagenomicData_output/relative_abundance.parquet").set_index("sample_id")

# taxa shared by all three models — used for fair Bray-Curtis comparison
taxa_mrvi   = pd.read_csv("mrvi_output/feature_taxa.csv")["taxon"].tolist()
taxa_ltn    = open("mrvi_ltn_output/taxa_used.txt").read().splitlines()
shared_taxa = [t for t in taxa_mrvi if t in set(taxa_ltn)]   # 70 taxa

# ═══════════════════════════════════════════════════════════════════════════════
# 2.  Align samples
# ═══════════════════════════════════════════════════════════════════════════════

shared_ids = (z_mrvi.index
              .intersection(z_hurdle.index)
              .intersection(z_ltn.index))
print(f"Shared samples: {len(shared_ids)}")

z_mrvi   = z_mrvi.loc[shared_ids]
z_hurdle = z_hurdle.loc[shared_ids]
z_ltn    = z_ltn.loc[shared_ids]
p_obs    = p_obs.loc[shared_ids]
psi      = psi.loc[shared_ids]
meta_s   = meta.loc[shared_ids]
abund_s  = abund.loc[shared_ids, shared_taxa]   # 70 shared taxa

# ═══════════════════════════════════════════════════════════════════════════════
# 3.  Standard microbiome metrics
# ═══════════════════════════════════════════════════════════════════════════════

# ── 3a. Alpha diversity ───────────────────────────────────────────────────────

X = abund_s.values.astype(np.float32)  # (N, 70)

shannon_div  = np.array([scipy_entropy(x[x > 0]) for x in X])
richness     = (X > 0).sum(axis=1).astype(float)
zero_frac    = (X == 0).mean(axis=1)

# ── 3b. Bray-Curtis dissimilarity matrix (on shared taxa) ────────────────────
# BC(i,j) = 1 - 2*sum(min(xi,xj)) / (sum(xi)+sum(xj))
# We subsample for the UMAP to keep it manageable.

print("Computing Bray-Curtis …")
N_SUB = min(3000, len(shared_ids))
rng   = np.random.default_rng(42)
sub_idx = rng.choice(len(shared_ids), N_SUB, replace=False)
sub_idx.sort()

X_sub = X[sub_idx]

def bray_curtis_matrix(A):
    """Vectorised Bray-Curtis on (N, G) relative-abundance matrix."""
    min_sum  = np.minimum(A[:, None, :], A[None, :, :]).sum(-1)   # (N, N)
    row_sums = A.sum(-1)
    denom    = row_sums[:, None] + row_sums[None, :]
    denom    = np.where(denom == 0, 1, denom)
    return 1.0 - 2.0 * min_sum / denom

bc_mat = bray_curtis_matrix(X_sub)

# ── 3c. PCoA on Bray-Curtis (for comparison with latent UMAPs) ───────────────

def pcoa(D):
    """Principal Coordinate Analysis on a distance matrix D."""
    n = len(D)
    D2 = D ** 2
    H  = np.eye(n) - np.ones((n, n)) / n
    B  = -0.5 * H @ D2 @ H
    vals, vecs = eigh(B)
    order = np.argsort(-vals)
    vals, vecs = vals[order], vecs[:, order]
    pos_mask = vals > 0
    coords   = vecs[:, pos_mask] * np.sqrt(vals[pos_mask])
    return coords, vals[pos_mask]

print("Computing PCoA …")
pcoa_coords, pcoa_eigs = pcoa(bc_mat)
var_explained = pcoa_eigs[:2] / pcoa_eigs.sum() * 100

# ═══════════════════════════════════════════════════════════════════════════════
# 4.  UMAP projections
# ═══════════════════════════════════════════════════════════════════════════════

print("Computing UMAPs …")
umap_kw = dict(n_components=2, random_state=42, n_neighbors=30, min_dist=0.3)

emb = {
    "MrVI":       umap.UMAP(**umap_kw).fit_transform(z_mrvi.values),
    "Hurdle-v2":  umap.UMAP(**umap_kw).fit_transform(z_hurdle.values),
    "MrVI-LTN":   umap.UMAP(**umap_kw).fit_transform(z_ltn.values),
}

# ═══════════════════════════════════════════════════════════════════════════════
# 5.  Colour palettes
# ═══════════════════════════════════════════════════════════════════════════════

def clip_to_top(s, n, other="other"):
    top = s.value_counts().head(n).index
    return s.where(s.isin(top), other)

disease_plot = clip_to_top(meta_s["disease"].fillna("unknown"), 8)
study_plot   = clip_to_top(meta_s["study_name"].fillna("unknown"), 12)

def make_pal(series, cmap="tab10"):
    cats = sorted(series.unique())
    cm   = plt.get_cmap(cmap)
    return {c: cm(i / max(len(cats)-1, 1)) for i, c in enumerate(cats)}

disease_pal = make_pal(disease_plot, "tab10")
study_pal   = make_pal(study_plot,   "tab20")

# For the PCoA / subsample, pull labels
disease_sub = disease_plot.iloc[sub_idx]
study_sub   = study_plot.iloc[sub_idx]

MODEL_COL = {"MrVI": "#1f77b4", "Hurdle-v2": "#ff7f0e", "MrVI-LTN": "#d62728"}
MODEL_LS  = {"MrVI": "-",       "Hurdle-v2": ":",        "MrVI-LTN": "--"}

# Disease order by frequency (for violins)
disease_order = [d for d in disease_plot.value_counts().index
                 if d != "other" and (disease_plot == d).sum() > 20] + ["other"]
disease_order = [d for d in disease_order if (disease_plot == d).sum() > 20]

# ═══════════════════════════════════════════════════════════════════════════════
# 6.  Figure
# ═══════════════════════════════════════════════════════════════════════════════

fig = plt.figure(figsize=(26, 28))
fig.patch.set_facecolor("#f7f7f7")

gs = fig.add_gridspec(
    5, 4, hspace=0.46, wspace=0.28,
    left=0.05, right=0.975, top=0.955, bottom=0.035
)

SCATTER_KW = dict(s=2.5, alpha=0.4, linewidths=0, rasterized=True)
TITLE_KW   = dict(fontsize=10.5, fontweight="bold", pad=5)
TICK_KW    = dict(labelsize=8)
LEG_KW     = dict(fontsize=6.5, markerscale=4, framealpha=0.6,
                  handlelength=0.6, borderpad=0.3, labelspacing=0.25)

# ── Row 0: Training curves ─────────────────────────────────────────────────────

def minmax(s):
    lo, hi = s.min(), s.max()
    return (s - lo) / max(hi - lo, 1e-9)

RECON_COL = {"MrVI": "recon", "Hurdle-v2": "dir_loss", "MrVI-LTN": "recon"}

for col_i, (col_map, title, normalise) in enumerate([
    ({"MrVI": "loss",     "Hurdle-v2": "loss",       "MrVI-LTN": "loss"},
     "Total loss (normalised)", True),
    (RECON_COL,
     "Recon loss (normalised)", True),
    ({"MrVI": "kl_u",    "Hurdle-v2": "kl_u",        "MrVI-LTN": "kl_u"},
     "KL_u (raw)", False),
    ({"MrVI": "zu_penalty","Hurdle-v2":"zu_penalty",  "MrVI-LTN": "zu_penalty"},
     "z~u penalty (raw)", False),
]):
    ax = fig.add_subplot(gs[0, col_i])
    for name, df in hist.items():
        col = col_map[name]
        if col not in df.columns:
            continue
        vals = minmax(df[col]) if normalise else df[col]
        ax.plot(df["epoch"], vals, color=MODEL_COL[name], lw=1.6,
                ls=MODEL_LS[name], label=name)
    ax.set_title(title, **TITLE_KW)
    ax.set_xlabel("Epoch", fontsize=8)
    ax.tick_params(**TICK_KW)
    ax.spines[["top", "right"]].set_visible(False)
    if col_i == 0:
        ax.legend(fontsize=8, framealpha=0.6)

# ── Rows 1–2: UMAPs (3 model cols + PCoA reference col) ───────────────────────

MODEL_ORDER = [("MrVI", emb["MrVI"]), ("Hurdle-v2", emb["Hurdle-v2"]),
               ("MrVI-LTN", emb["MrVI-LTN"])]

for row_offset, (color_series, pal, row_label, sub_series) in enumerate([
    (disease_plot, disease_pal, "disease", disease_sub),
    (study_plot,   study_pal,   "study",   study_sub),
]):
    row = row_offset + 1

    # Model UMAP panels (cols 0-2)
    for col_i, (name, coords) in enumerate(MODEL_ORDER):
        ax = fig.add_subplot(gs[row, col_i])
        for grp in sorted(color_series.unique()):
            mask = color_series.values == grp
            ax.scatter(coords[mask, 0], coords[mask, 1],
                       color=pal[grp], label=grp, **SCATTER_KW)
        ax.set_title(f"{name}  —  z  [{row_label}]", **TITLE_KW)
        ax.set_xticks([]); ax.set_yticks([])
        ax.spines[["top","right","left","bottom"]].set_visible(False)
        if col_i == 0:
            handles = [mpatches.Patch(color=pal[g], label=g) for g in sorted(pal)]
            ax.legend(handles=handles, **LEG_KW,
                      loc="upper right", title=row_label, title_fontsize=7)

    # Col 3: PCoA on Bray-Curtis (reference)
    ax_ref = fig.add_subplot(gs[row, 3])
    for grp in sorted(sub_series.unique()):
        mask = sub_series.values == grp
        ax_ref.scatter(pcoa_coords[mask, 0], pcoa_coords[mask, 1],
                       color=pal[grp], label=grp, **SCATTER_KW)
    ax_ref.set_title(
        f"Bray-Curtis PCoA  [{row_label}]\n"
        f"PC1={var_explained[0]:.1f}%  PC2={var_explained[1]:.1f}%",
        **TITLE_KW,
    )
    ax_ref.set_xlabel(f"PC1 ({var_explained[0]:.1f}%)", fontsize=7)
    ax_ref.set_ylabel(f"PC2 ({var_explained[1]:.1f}%)", fontsize=7)
    ax_ref.tick_params(**TICK_KW)
    ax_ref.spines[["top","right"]].set_visible(False)

# ── Row 3: Alpha diversity + Zero fraction ─────────────────────────────────────

def violin_by_disease(ax, values, order, pal, ylabel, title):
    data   = [values[disease_plot == d] for d in order]
    parts  = ax.violinplot(data, positions=range(len(order)),
                           showmedians=True, widths=0.7)
    for pc, d in zip(parts["bodies"], order):
        pc.set_facecolor(pal.get(d, "#aaaaaa"))
        pc.set_alpha(0.75)
    parts["cmedians"].set_color("k"); parts["cmedians"].set_linewidth(1.5)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=38, ha="right", fontsize=7)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.set_title(title, **TITLE_KW)
    ax.tick_params(**TICK_KW)
    ax.spines[["top","right"]].set_visible(False)

ax_sh = fig.add_subplot(gs[3, 0])
violin_by_disease(ax_sh, shannon_div, disease_order, disease_pal,
                  "Shannon entropy", "Shannon α-diversity")

ax_ri = fig.add_subplot(gs[3, 1])
violin_by_disease(ax_ri, richness, disease_order, disease_pal,
                  "Observed richness (# taxa)", "Observed richness")

ax_zf = fig.add_subplot(gs[3, 2])
violin_by_disease(ax_zf, zero_frac, disease_order, disease_pal,
                  "Zero fraction", "Per-sample zero fraction\n(sparsity)")

# Col 3: Bray-Curtis intra-group dispersion (beta diversity)
ax_bd = fig.add_subplot(gs[3, 3])
dispersions, disp_labels = [], []
for d in disease_order:
    mask = disease_plot.values == d
    if mask.sum() < 5:
        continue
    idx = np.where(mask)[0]
    # Only use samples that appear in sub_idx for speed
    sub_in_group = np.intersect1d(idx, sub_idx)
    if len(sub_in_group) < 3:
        continue
    mapped = [np.where(sub_idx == i)[0][0] for i in sub_in_group
              if i in sub_idx]
    if len(mapped) < 3:
        continue
    bc_group = bc_mat[np.ix_(mapped, mapped)]
    upper    = bc_group[np.triu_indices(len(mapped), k=1)]
    dispersions.append(upper)
    disp_labels.append(d)

parts_bd = ax_bd.violinplot(dispersions, positions=range(len(disp_labels)),
                             showmedians=True, widths=0.7)
for pc, d in zip(parts_bd["bodies"], disp_labels):
    pc.set_facecolor(disease_pal.get(d, "#aaaaaa"))
    pc.set_alpha(0.75)
parts_bd["cmedians"].set_color("k"); parts_bd["cmedians"].set_linewidth(1.5)
ax_bd.set_xticks(range(len(disp_labels)))
ax_bd.set_xticklabels(disp_labels, rotation=38, ha="right", fontsize=7)
ax_bd.set_ylabel("Bray-Curtis distance", fontsize=8)
ax_bd.set_title("Intra-group β-diversity\n(Bray-Curtis dispersion)", **TITLE_KW)
ax_bd.tick_params(**TICK_KW)
ax_bd.spines[["top","right"]].set_visible(False)

# ── Row 4: Model-specific outputs ─────────────────────────────────────────────

# 4a: MrVI — latent norm distribution by disease
ax_mn = fig.add_subplot(gs[4, 0])
z_norms = np.linalg.norm(z_mrvi.values, axis=1)
violin_by_disease(ax_mn, z_norms, disease_order, disease_pal,
                  "‖z‖₂", "MrVI: latent norm by disease")

# 4b: Hurdle-v2 — mean predicted presence by disease
ax_po = fig.add_subplot(gs[4, 1])
mean_pobs = p_obs.values.mean(axis=1)
violin_by_disease(ax_po, mean_pobs, disease_order, disease_pal,
                  "Mean p_obs across taxa",
                  "Hurdle-v2: predicted taxon\npresence by disease")

# 4c: LTN — mean |ψ| (tree signal strength) by disease
ax_ps = fig.add_subplot(gs[4, 2])
mean_abs_psi = psi.abs().values.mean(axis=1)
violin_by_disease(ax_ps, mean_abs_psi, disease_order, disease_pal,
                  "Mean |ψ| across nodes",
                  "MrVI-LTN: tree-node signal\nstrength by disease")

# 4d: Summary table
ax_tb = fig.add_subplot(gs[4, 3])
ax_tb.axis("off")

rows = []
for d in disease_order:
    mask = disease_plot == d
    n    = mask.sum()
    rows.append([
        d,
        str(n),
        f"{np.median(shannon_div[mask]):.2f}",
        f"{np.median(richness[mask]):.0f}",
        f"{np.median(zero_frac[mask]):.2f}",
        f"{np.median(mean_pobs[mask]):.3f}",
        f"{np.median(mean_abs_psi[mask]):.2f}",
    ])

tbl = ax_tb.table(
    cellText=rows,
    colLabels=["Disease", "N", "Shannon", "Richness",
               "Zero\nfrac", "p_obs\n(Hurdle)", "|ψ|\n(LTN)"],
    cellLoc="center", loc="center",
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(7)
tbl.scale(1.05, 1.55)
ax_tb.set_title("Median metrics per disease group", **TITLE_KW)

# ── Supertitle & save ──────────────────────────────────────────────────────────

fig.suptitle(
    "MrVI  ·  MrVI-Hurdle-v2  ·  MrVI-LTN  —  microbiome sample comparison\n"
    "Latent spaces vs Bray-Curtis PCoA reference  ·  α & β diversity  ·  model-specific outputs",
    fontsize=13, fontweight="bold", y=0.972,
)

out_path = OUT_DIR / "comparison_all_models.png"
fig.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\nSaved → {out_path}")
plt.close(fig)
