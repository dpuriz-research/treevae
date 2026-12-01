"""How much batch signal vs. disease signal is actually recoverable from
disease_nonnewborn, and does the u/z decomposition separate them the way the
conditioning contract claims? Three feature spaces (raw CLR composition, u,
z) x two targets (batch identity, primary disease) via the dashboard's C2ST
MLP classifier (dashboard/lib/c2st.py), balanced classes, 5-fold CV.

Uses the completed, gate-free DTM VAE run in
outputs/gold/disease_nonnewborn/disease_nonnewborn_zoo_vae_dtm_nogate/.
Its z_latents.parquet is row-aligned with the cohort loader because
train_treevae.py writes latents with shuffle=False.
"""
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "dashboard"))
OUT = Path(__file__).resolve().parent / "deck_assets"

from lib.c2st import run_c2st_multi, adaptive_arch
from lib.diversity import clr

#: disease_nonnewborn spans four disease strata, so disease-signal retention can
#: be tested directly after the batch-corrected latent is inferred.
COHORTS = {
    "disease_nonnewborn": dict(
        run="disease_nonnewborn_zoo_vae_dtm_nogate",
        cfgdir="zoo", pheno="disease", pheno_label="disease (4 strata)"),
}

INK = "#1A1A1A"; MUTED = "#5A5A5A"; ACCENT = "#2B5C8A"; RULE = "#D8D8D8"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "text.color": INK, "axes.edgecolor": RULE, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.titlecolor": INK,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.size": 12,
})


def primary_disease(s):
    if s == "healthy":
        return "healthy"
    for d in ("IBD", "CRC", "T2D"):
        if d in s:
            return d
    return "other"


def bmi_tertiles(meta):
    """BMI -> low/mid/high tertiles; NaN rows are excluded by the mask."""
    b = pd.to_numeric(meta["BMI"], errors="coerce")
    q = b.quantile([1/3, 2/3]).values
    lab = pd.Series(np.where(b <= q[0], "BMI low",
                    np.where(b <= q[1], "BMI mid", "BMI high")), index=meta.index)
    return lab.where(b.notna(), other=None)


def load_features(cohort, spec):
    run_dir = ROOT / "outputs/gold" / cohort / spec["run"]
    lat = pd.read_parquet(run_dir / "z_latents.parquet").reset_index(drop=True)

    from treevae.loader import load_bundle
    cfg = json.loads((ROOT / "configs/treevae" / spec["cfgdir"] / f"{spec['run']}.json").read_text())
    bundle = load_bundle(cfg, ROOT)
    props = bundle["dataset"].props.numpy()
    # Take metadata straight from the bundle rather than a pre-exported parquet:
    # it is guaranteed row-aligned with props/latents, and every cohort has one
    # without needing a separate export step. Cache it for the EDA figures.
    meta = bundle["metadata"].reset_index(drop=True)
    mp = OUT / f"{cohort}_meta.parquet"
    if not mp.exists():
        try:
            meta.to_parquet(mp)
        except Exception:  # noqa: BLE001 - object columns can defeat parquet
            pass
    assert len(props) == len(meta) == len(lat), (
        f"row mismatch: props={len(props)} meta={len(meta)} latents={len(lat)}")
    X_raw = clr(props)

    u_cols = [c for c in lat.columns if c.startswith("u")]
    z_cols = [c for c in lat.columns if c.startswith("z")]
    X_u = lat[u_cols].values
    X_z = lat[z_cols].values

    meta = meta.copy()
    if spec["pheno"] == "disease":
        meta["pheno"] = meta["disease"].map(primary_disease)
        meta["pheno_keep"] = meta["pheno"].isin(["healthy", "IBD", "CRC", "T2D"])
    else:
        meta["pheno"] = bmi_tertiles(meta)
        meta["pheno_keep"] = meta["pheno"].notna()
    return X_raw, X_u, X_z, meta


def run_probe(X, labels, arch_source, seed=0):
    groups = {lab: X[labels == lab] for lab in pd.unique(labels)}
    groups = {k: v for k, v in groups.items() if len(v) >= 10}
    arch = adaptive_arch(arch_source, n_samples=min(len(v) for v in groups.values()),
                         n_features=X.shape[1], n_classes=len(groups))
    res = run_c2st_multi(groups, arch, seed=seed, n_splits=5)
    chance = 1.0 / len(groups)
    return res["acc_mean"], res["acc_std"], chance, len(groups), res["n_per_group"]


if __name__ == "__main__":
    all_rows = []
    for cohort, spec in COHORTS.items():
        try:
            X_raw, X_u, X_z, meta = load_features(cohort, spec)
        except Exception as e:  # noqa: BLE001
            import traceback; traceback.print_exc()
            print(f"SKIP {cohort}: {type(e).__name__}: {e}")
            continue

        # batch probe: the 8 largest studies, so the multi-class problem is
        # balanced (study sizes span two orders of magnitude).
        top = meta["study_name"].value_counts().head(8).index.tolist()
        bmask = meta["study_name"].isin(top).values
        blab = meta["study_name"].values

        pmask = meta["pheno_keep"].values
        plab = meta["pheno"].values

        for space_name, X in [("raw CLR", X_raw), ("u (batch-corrected)", X_u),
                              ("z (batch-specific)", X_z)]:
            acc, std, ch, k, n = run_probe(X[bmask], blab[bmask], "cmd")
            all_rows.append((cohort, "batch (top 8 studies)", space_name, acc, std, ch, k, n))
            acc, std, ch, k, n = run_probe(X[pmask], plab[pmask], "cmd")
            all_rows.append((cohort, spec["pheno_label"], space_name, acc, std, ch, k, n))
            print(f"  {cohort} / {space_name} done")

    df = pd.DataFrame(all_rows, columns=["cohort", "target", "space", "acc", "std",
                                         "chance", "k", "n_per_class"])
    df["ratio"] = df["acc"] / df["chance"]
    df.to_csv(OUT / "batch_disease_signal.csv", index=False)

    print(df.to_string())

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    spaces = ["raw CLR", "u (batch-corrected)", "z (batch-specific)"]
    colors = [ACCENT, "#8AA9C8", "#C0724A"]
    for ax, target in zip(axes, ["batch (top 8 studies)", "disease (4 strata)"]):
        sub = df[df["target"] == target].set_index("space").loc[spaces]
        x = np.arange(len(spaces))
        bars = ax.bar(x, sub["ratio"], color=colors, width=0.55,
                      edgecolor="white", linewidth=0.6)
        for xi, (acc, ratio) in enumerate(zip(sub["acc"], sub["ratio"])):
            ax.text(xi, ratio + 0.05, f"{acc*100:.0f}% acc\n{ratio:.1f}×", ha="center",
                    fontsize=10, color=INK)
        ax.axhline(1.0, color=MUTED, linestyle="--", linewidth=1.1)
        ax.text(len(spaces) - 0.4, 1.05, "chance", fontsize=9, color=MUTED)
        ax.set_xticks(x); ax.set_xticklabels(spaces, fontsize=10.5)
        ax.set_ylabel("balanced accuracy / chance")
        k = int(sub["k"].iloc[0])
        ax.set_title(f"{target}  (k={k} classes)", fontsize=13, fontweight="bold", loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color=RULE, linewidth=0.6, alpha=0.6)
        ax.set_axisbelow(True)
    fig.suptitle("disease_nonnewborn — how separable is batch vs. disease, and by which representation?",
                 fontsize=14, fontweight="bold", y=1.04)
    fig.tight_layout()
    fig.savefig(OUT / "fig_batch_disease_signal.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved fig_batch_disease_signal.png")
