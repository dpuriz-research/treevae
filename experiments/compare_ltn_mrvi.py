"""
compare_ltn_mrvi.py — Side-by-side comparison of MrVI and MrVI-LTN.

Produces: mrvi_ltn_output/comparison_mrvi_vs_ltn.png
  Row 1 — Training curves: loss, recon, KL_u, zu_penalty
  Row 2 — UMAP of z (MrVI) vs z (LTN) coloured by disease
  Row 3 — UMAP of z (MrVI) vs h (LTN, batch-corrected) coloured by study_name
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
import umap

# ── Load outputs ──────────────────────────────────────────────────────────────

z_mrvi_df = pd.read_parquet("mrvi_output/z_latents.parquet").set_index("sample_id")
z_ltn_df  = pd.read_parquet("mrvi_ltn_output/z_latents.parquet")
h_ltn_df  = pd.read_parquet("mrvi_ltn_output/h_latents.parquet")

hist_mrvi = pd.read_csv("mrvi_output/training_history.csv")
hist_ltn  = pd.read_csv("mrvi_ltn_output/training_history.csv")

meta = (
    pd.read_parquet("curatedMetagenomicData_output/sample_metadata.parquet")
    .set_index("sample_id")
)

# Align metadata to the LTN index (which is the shared sample order)
shared_ids   = z_ltn_df.index
meta_aligned = meta.loc[shared_ids]
z_mrvi       = z_mrvi_df.loc[shared_ids].values
z_ltn        = z_ltn_df.values
h_ltn        = h_ltn_df.values

print(f"Samples: {len(shared_ids)}")

# ── Colour palettes ───────────────────────────────────────────────────────────

def make_palette(labels, cmap_name="tab20"):
    uniq = sorted(labels.unique())
    cmap = plt.get_cmap(cmap_name)
    return {v: cmap(i / max(len(uniq) - 1, 1)) for i, v in enumerate(uniq)}

disease_col   = meta_aligned["disease"].fillna("unknown")
study_col     = meta_aligned["study_name"].fillna("unknown")

# Keep only the top-8 diseases by count; merge the rest into "other"
top_diseases = disease_col.value_counts().head(8).index
disease_plot = disease_col.where(disease_col.isin(top_diseases), other="other")

top_studies  = study_col.value_counts().head(12).index
study_plot   = study_col.where(study_col.isin(top_studies), other="other")

disease_pal = make_palette(disease_plot)
study_pal   = make_palette(study_plot, "tab20b")

# ── UMAP projections ──────────────────────────────────────────────────────────

print("Computing UMAPs …")
reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=30, min_dist=0.3)

emb_z_mrvi = reducer.fit_transform(z_mrvi)
emb_z_ltn  = reducer.fit_transform(z_ltn)
emb_h_ltn  = reducer.fit_transform(h_ltn)

# ── Figure ────────────────────────────────────────────────────────────────────

fig = plt.figure(figsize=(20, 18))
fig.patch.set_facecolor("#f8f8f8")

gs = fig.add_gridspec(3, 4, hspace=0.45, wspace=0.32,
                      left=0.06, right=0.97, top=0.94, bottom=0.04)

SCATTER_KW = dict(s=2, alpha=0.35, linewidths=0, rasterized=True)
TITLE_KW   = dict(fontsize=11, fontweight="bold", pad=6)
LEGEND_KW  = dict(fontsize=7, markerscale=3, framealpha=0.6,
                  handlelength=0.8, borderpad=0.4, labelspacing=0.3)


# ─────────────────────────────────────────────────────────────────────────────
# Row 0 — Training curves
# ─────────────────────────────────────────────────────────────────────────────

curve_specs = [
    ("loss",       "Total loss",    True),
    ("recon",      "Recon loss",    True),
    ("kl_u",       "KL (u)",        False),
    ("zu_penalty", "z~u penalty",   False),
]

for col_i, (col, title, negate) in enumerate(curve_specs):
    ax = fig.add_subplot(gs[0, col_i])
    for df, label, color, ls in [
        (hist_mrvi, "MrVI",     "#1f77b4", "-"),
        (hist_ltn,  "MrVI-LTN", "#d62728", "--"),
    ]:
        if col not in df.columns:
            continue
        vals = -df[col] if negate else df[col]
        ax.plot(df["epoch"], vals, color=color, lw=1.5, ls=ls, label=label)
    ax.set_title(title, **TITLE_KW)
    ax.set_xlabel("Epoch", fontsize=8)
    if col_i == 0:
        ax.legend(fontsize=8)
    ax.tick_params(labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)


# ─────────────────────────────────────────────────────────────────────────────
# Row 1 — z coloured by disease (MrVI left, LTN right; two columns each)
# ─────────────────────────────────────────────────────────────────────────────

def scatter_umap(ax, emb, color_series, palette, title, legend=False):
    for grp in sorted(color_series.unique()):
        mask = (color_series == grp).values
        ax.scatter(emb[mask, 0], emb[mask, 1],
                   color=palette[grp], label=grp, **SCATTER_KW)
    ax.set_title(title, **TITLE_KW)
    ax.set_xticks([]); ax.set_yticks([])
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    if legend:
        handles = [mpatches.Patch(color=palette[g], label=g)
                   for g in sorted(palette)]
        ax.legend(handles=handles, **LEGEND_KW,
                  loc="upper right", title="disease", title_fontsize=7)

ax_z_mrvi_d = fig.add_subplot(gs[1, :2])
ax_z_ltn_d  = fig.add_subplot(gs[1, 2:])

scatter_umap(ax_z_mrvi_d, emb_z_mrvi, disease_plot, disease_pal,
             "MrVI  —  z  (coloured by disease)", legend=True)
scatter_umap(ax_z_ltn_d,  emb_z_ltn,  disease_plot, disease_pal,
             "MrVI-LTN  —  z  (coloured by disease)")


# ─────────────────────────────────────────────────────────────────────────────
# Row 2 — batch-corrected representations coloured by study
# ─────────────────────────────────────────────────────────────────────────────
#   MrVI:     z is the disease-conditional latent (closest to LTN h)
#   MrVI-LTN: h = z + g^{z→h}(z, b)  is the batch-corrected latent

ax_z_mrvi_s = fig.add_subplot(gs[2, :2])
ax_h_ltn_s  = fig.add_subplot(gs[2, 2:])

scatter_umap(ax_z_mrvi_s, emb_z_mrvi, study_plot, study_pal,
             "MrVI  —  z  (coloured by study)", legend=True)
scatter_umap(ax_h_ltn_s,  emb_h_ltn,  study_plot, study_pal,
             "MrVI-LTN  —  h  (batch-corrected, coloured by study)")

# Row legends
for ax, legend_title in [(ax_z_mrvi_s, "study"), (ax_h_ltn_s, "study")]:
    handles = [mpatches.Patch(color=study_pal[g], label=g)
               for g in sorted(study_pal)]
    ax.legend(handles=handles, **LEGEND_KW,
              loc="upper right", title=legend_title, title_fontsize=7)


# ─────────────────────────────────────────────────────────────────────────────
# Super-title and save
# ─────────────────────────────────────────────────────────────────────────────

fig.suptitle("MrVI vs MrVI-LTN  —  matched architecture, same data",
             fontsize=14, fontweight="bold", y=0.975)

out_path = Path("mrvi_ltn_output/comparison_mrvi_vs_ltn.png")
fig.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"Saved → {out_path}")
plt.close(fig)
