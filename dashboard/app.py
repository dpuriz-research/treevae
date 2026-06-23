"""TreeRatioVAE EDA dashboard.

Local Streamlit app for exploring the two microbiome sources (curatedMetagenomic-
Data + Human Microbiome Compendium), viewing the phylogenetic / taxonomic trees on
disk, importing training curves + evaluation plots from prior runs, and running
Bray-Curtis PCoA by batch (or with batches combined).

Run:  streamlit run dashboard/app.py   (or: ./dashboard/run_dashboard.sh)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from lib import diversity, io, runs, trees

st.set_page_config(page_title="TreeRatioVAE EDA", layout="wide",
                   initial_sidebar_state="expanded")

SOURCES = {"cMD (curatedMetagenomicData)": "cmd",
           "HMC (Human Microbiome Compendium)": "hmc"}


# ── shared dataset controls ───────────────────────────────────────────────────
def dataset_controls(key: str) -> tuple[str, dict, dict]:
    """Sidebar/inline controls -> (source, opts, loaded bundle)."""
    label = st.selectbox("Data source", list(SOURCES), key=f"src_{key}")
    source = SOURCES[label]
    opts: dict = {}
    c1, c2, c3 = st.columns(3)
    with c1:
        opts["min_prevalence"] = st.slider(
            "Min prevalence", 0.0, 0.9, 0.15, 0.05, key=f"prev_{key}")
    if source == "cmd":
        with c2:
            opts["body_site"] = st.selectbox(
                "Body site", ["stool", "(all)"], key=f"bs_{key}")
        with c3:
            opts["max_taxa"] = st.number_input(
                "Max taxa (0 = all prevalent)", 0, 2000, 0, 25, key=f"mt_{key}")
    else:
        with c2:
            opts["max_samples"] = st.select_slider(
                "Max samples (subsample)", [1000, 2000, 5000, 10000, 20000],
                value=5000, key=f"ms_{key}")
        with c3:
            opts["stool_only"] = st.checkbox("Stool only", True, key=f"so_{key}")
    ds = io.get_dataset(source, **opts)
    return source, opts, ds


def df_for_color(ds: dict, col: str) -> pd.Series:
    s = ds["meta"][col].astype("string").fillna("NA")
    return s


# ── Section: Data EDA ─────────────────────────────────────────────────────────
def page_eda():
    st.header("Data EDA")
    source, opts, ds = dataset_controls("eda")
    props, meta = ds["props"], ds["meta"]
    a, b, c, d = st.columns(4)
    a.metric("Samples", f"{len(props):,}")
    b.metric("Taxa", f"{props.shape[1]:,}")
    c.metric("Batches", f"{meta[ds['batch_col']].nunique():,}")
    if source == "hmc" and "n_total_stool" in ds:
        d.metric("Total stool (pop.)", f"{ds['n_total_stool']:,}")

    st.subheader("Metadata distribution")
    col = st.selectbox("Categorical column", ds["cat_cols"], key="eda_cat")
    is_disease = col == ds.get("disease_col")
    onehot = is_disease and st.checkbox(
        "Split multi-label diseases (one-hot — 'CAD;T2D' counts for CAD and T2D)",
        value=is_disease, key="eda_onehot")
    if onehot:
        oh = io.multilabel_onehot(meta[col])
        vc = oh.sum(0).sort_values(ascending=False).head(30)
        title = f"Samples per {col} (one-hot, top 30)"
    else:
        vc = df_for_color(ds, col).value_counts().head(30)
        title = f"Samples per {col} (top 30)"
    st.plotly_chart(px.bar(x=vc.index.astype(str), y=vc.values,
                           labels={"x": col, "y": "samples"}, title=title),
                    use_container_width=True)

    st.subheader("Taxa prevalence & mean abundance")
    top_n = st.slider("Top taxa", 5, 60, 25, key="eda_topn")
    prev = (props > 0).mean(0).sort_values(ascending=False).head(top_n)
    mean_ab = props.mean(0).reindex(prev.index)
    tax = pd.DataFrame({"taxon": [trees._clean_label(t) for t in prev.index],
                        "prevalence": prev.values,
                        "mean_abundance": mean_ab.values})
    cc1, cc2 = st.columns(2)
    cc1.plotly_chart(px.bar(tax, x="prevalence", y="taxon", orientation="h",
                            title="Prevalence").update_yaxes(autorange="reversed"),
                     use_container_width=True)
    cc2.plotly_chart(px.bar(tax, x="mean_abundance", y="taxon", orientation="h",
                            title="Mean relative abundance"
                            ).update_yaxes(autorange="reversed"),
                     use_container_width=True)

    st.subheader("Alpha diversity")
    alpha = diversity.alpha_diversity(props.values)
    metric = st.selectbox("Metric", ["richness", "shannon", "simpson", "pielou"],
                          key="eda_alpha")
    grp = st.selectbox("Group by", ["(none)"] + ds["cat_cols"], key="eda_alpha_grp")
    alpha = alpha.copy()
    if grp != "(none)":
        g = df_for_color(ds, grp).values
        top = pd.Series(g).value_counts().head(15).index
        alpha["group"] = [x if x in set(top) else "other" for x in g]
        fig = px.box(alpha, x="group", y=metric, points=False,
                     title=f"{metric} by {grp}")
        fig.update_xaxes(categoryorder="median descending")
    else:
        fig = px.histogram(alpha, x=metric, nbins=40, title=f"{metric} distribution")
    st.plotly_chart(fig, use_container_width=True)


# ── Section: Trees ────────────────────────────────────────────────────────────
def page_trees():
    st.header("Phylogenetic / Taxonomic trees")
    which = st.radio("Tree", ["cMD — MetaPhlAn3 species (pruned)",
                              "HMC — genus taxonomy"], horizontal=True)
    prev = st.slider("Min prevalence (taxa kept)", 0.05, 0.6, 0.15, 0.05,
                     key="tree_prev")
    try:
        if which.startswith("cMD"):
            tree, taxa = trees.cmd_tree(prev)
            title = f"MetaPhlAn3 species tree — {len(taxa)} prevalent stool taxa"
        else:
            ms = st.select_slider("HMC subsample (for prevalence)",
                                  [1000, 2000, 5000, 10000], value=5000,
                                  key="tree_ms")
            tree, taxa = trees.hmc_tree(prev, ms)
            title = f"HMC genus taxonomy tree — {len(taxa)} genera"
    except Exception as e:  # noqa: BLE001
        st.error(f"Failed to build tree: {e}")
        return
    st.caption(f"{len(taxa)} leaves · {sum(1 for n in tree.traverse() if not n.is_leaf())} interior nodes")
    st.plotly_chart(trees.tree_figure(tree, title), use_container_width=True)


# ── Section: Training curves ──────────────────────────────────────────────────
def page_training():
    st.header("Training curves")
    found = runs.find_runs()
    if not found:
        st.info("No training_history.csv found under outputs/.")
        return
    names = [r["name"] for r in found]
    picked = st.multiselect("Runs", names, default=names[:2])
    if not picked:
        return
    by_name = {r["name"]: r for r in found}
    histories = {n: runs.load_history(by_name[n]["history"]) for n in picked}

    common_cols = sorted(set.intersection(
        *[set(h.columns) for h in histories.values()]) - {"epoch", "beta", "dt"})
    default_metrics = [m for m in ["train_loss", "val_loss"] if m in common_cols]
    metrics = st.multiselect("Metrics", common_cols,
                             default=default_metrics or common_cols[:2])
    logy = st.checkbox("Log y-axis", False)
    if not metrics:
        return

    rows = []
    for name, h in histories.items():
        for m in metrics:
            if m in h.columns:
                rows.append(pd.DataFrame({"epoch": h["epoch"], "value": h[m],
                                          "run": name, "metric": m}))
    long = pd.concat(rows, ignore_index=True)
    fig = px.line(long, x="epoch", y="value", color="run",
                  line_dash="metric" if len(metrics) > 1 else None,
                  log_y=logy, title="Training history")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Final-epoch metrics")
    summary = pd.DataFrame({n: h.iloc[-1] for n, h in histories.items()}).T
    st.dataframe(summary[[c for c in metrics if c in summary.columns]],
                 use_container_width=True)


# ── Section: Evaluation plots ─────────────────────────────────────────────────
def page_eval():
    st.header("Evaluation plots (by batch)")
    img_dirs = runs.find_image_dirs()
    if not img_dirs:
        st.info("No PNGs found under outputs/.")
        return
    folder = st.selectbox("Output folder", list(img_dirs), key="eval_dir")
    images = img_dirs[folder]
    flt = st.text_input("Filter by filename / batch (substring)", "")
    if flt:
        images = [p for p in images if flt.lower() in p.lower()]
    st.caption(f"{len(images)} image(s)")
    ncol = st.slider("Columns", 1, 4, 2, key="eval_ncol")
    cols = st.columns(ncol)
    for i, p in enumerate(images):
        with cols[i % ncol]:
            st.image(p, caption=p.split("/")[-1], use_container_width=True)

    from pathlib import Path
    csvs = runs.find_csvs(str((runs.OUTPUTS_DIR / folder)))
    if csvs:
        st.subheader("CSV summaries in this folder")
        csv = st.selectbox("CSV", csvs, key="eval_csv",
                           format_func=lambda p: Path(p).name)
        st.dataframe(pd.read_csv(csv), use_container_width=True)


# ── Section: PCoA ─────────────────────────────────────────────────────────────
def page_pcoa():
    st.header("PCoA — Bray-Curtis by batch")
    source, opts, ds = dataset_controls("pcoa")
    props, meta = ds["props"], ds["meta"]
    batch_col = ds["batch_col"]
    disease_col = ds.get("disease_col")
    # One-hot of the (multi-label) disease column over the full bundle.
    oh_full = io.multilabel_onehot(meta[disease_col]) if disease_col else None

    batches = meta[batch_col].astype(str).value_counts()
    chosen = st.multiselect(f"{batch_col}s (empty = all, capped)",
                            batches.index.tolist(),
                            default=batches.index[:4].tolist())

    with st.expander("More filters (metadata + disease one-hot)", expanded=True):
        fcol = st.selectbox("Filter by metadata column", ["(none)"] + ds["cat_cols"],
                            key="pcoa_filter_col")
        fvals = []
        if fcol != "(none)":
            uniq = sorted(meta[fcol].astype("string").fillna("NA").unique())
            fvals = st.multiselect(f"Keep {fcol} values (empty = all)", uniq,
                                   key="pcoa_filter_vals")
        sel_dis = []
        if disease_col:
            sel_dis = st.multiselect(
                f"Diseases — one-hot OR (col '{disease_col}'; multi-disease samples "
                "match any selected)", list(oh_full.columns), key="pcoa_dis")

    color_choices = [batch_col] + ds["cat_cols"]
    if disease_col:
        color_choices += ["disease (one-hot: highlight one)"]
    color_by = st.selectbox("Colour by", color_choices, key="pcoa_color")
    highlight = None
    if color_by.startswith("disease (one-hot"):
        highlight = st.selectbox("Highlight disease", list(oh_full.columns),
                                 key="pcoa_hl")

    cc1, cc2 = st.columns(2)
    mode = cc1.radio("Layout", ["Combined (one ordination)",
                                "Separate (one panel per batch)"], horizontal=True)
    cap = cc2.slider("Max samples (Bray-Curtis is O(N²))", 100, 2500, 800, 100)

    # ── apply filters ─────────────────────────────────────────────────────────
    keep = np.ones(len(meta), dtype=bool)
    if chosen:
        keep &= meta[batch_col].astype(str).isin(set(chosen)).values
    if fcol != "(none)" and fvals:
        keep &= meta[fcol].astype("string").fillna("NA").isin(set(fvals)).values
    if sel_dis:
        keep &= oh_full[sel_dis].any(axis=1).values
    props, meta = props[keep], meta[keep]
    if len(props) == 0:
        st.warning("No samples for the current selection.")
        return
    if len(props) > cap:
        idx = np.random.default_rng(0).choice(len(props), cap, replace=False)
        props, meta = props.iloc[idx], meta.iloc[idx]

    if highlight is not None:
        color_by = highlight
        color = np.where(oh_full.loc[meta.index, highlight].values,
                         f"has {highlight}", f"no {highlight}")
    else:
        color = meta[color_by].astype("string").fillna("NA").values

    if mode.startswith("Combined"):
        coords, frac = diversity.pcoa(diversity.bray_curtis_matrix(props.values))
        plot = pd.DataFrame({"PCo1": coords[:, 0], "PCo2": coords[:, 1],
                             color_by: color})
        fig = px.scatter(plot, x="PCo1", y="PCo2", color=color_by,
                         title=f"PCoA (Bray-Curtis) — {len(plot)} samples",
                         labels={"PCo1": f"PCo1 ({frac[0]*100:.1f}%)",
                                 "PCo2": f"PCo2 ({frac[1]*100:.1f}%)"})
        fig.update_traces(marker=dict(size=6, opacity=0.75))
        st.plotly_chart(fig, use_container_width=True)
    else:
        bvals = meta[batch_col].astype(str).values
        frames = []
        for bv in pd.unique(bvals):
            m = bvals == bv
            if m.sum() < 3:
                continue
            coords, _ = diversity.pcoa(diversity.bray_curtis_matrix(props.values[m]))
            frames.append(pd.DataFrame({"PCo1": coords[:, 0], "PCo2": coords[:, 1],
                                        "batch": bv,
                                        color_by: np.asarray(color)[m]}))
        if not frames:
            st.warning("Each batch needs ≥3 samples for a panel.")
            return
        plot = pd.concat(frames, ignore_index=True)
        fig = px.scatter(plot, x="PCo1", y="PCo2", color=color_by,
                         facet_col="batch", facet_col_wrap=3,
                         title="Per-batch PCoA (Bray-Curtis)")
        fig.update_traces(marker=dict(size=5, opacity=0.75))
        fig.update_yaxes(matches=None).update_xaxes(matches=None)
        st.plotly_chart(fig, use_container_width=True)


# ── Router ────────────────────────────────────────────────────────────────────
PAGES = {
    "Data EDA": page_eda,
    "Trees": page_trees,
    "Training curves": page_training,
    "Evaluation plots": page_eval,
    "PCoA (Bray-Curtis)": page_pcoa,
}

st.sidebar.title("TreeRatioVAE EDA")
choice = st.sidebar.radio("Section", list(PAGES))
st.sidebar.caption("Local dashboard · cMD + HMC")
PAGES[choice]()
