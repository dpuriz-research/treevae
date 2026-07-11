"""cmd_eda dashboard.

Local Streamlit app for exploring the two microbiome sources (curatedMetagenomic-
Data + Human Microbiome Compendium), viewing the phylogenetic / taxonomic trees on
disk, importing training curves + (timestamped) evaluation plots, comparing real
data against any trained model on alpha / beta diversity, and launching new
training / evaluation runs from the browser.

Run:  streamlit run dashboard/app.py   (or: ./dashboard/run_dashboard.sh)
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from lib import c2st, colors, diversity, filters, io, jobs, models, runs, trees
from lib.paths import ROOT

# Public/cloud defaults: public-safe and cMD-only. The private/local launcher
# explicitly sets these to 0 to expose model overlays, run control, and HMC.
MODEL_FREE = os.environ.get("DASHBOARD_MODEL_FREE", "1") != "0"
CMD_ONLY = os.environ.get("DASHBOARD_CMD_ONLY", "1") != "0"

st.set_page_config(page_title="cmd_eda", layout="wide",
                   initial_sidebar_state="expanded")

# let a Plotly chart wider than its column scroll horizontally (instead of being
# squashed) — used by the "by group" plots that can show every batch (grouped_x).
st.markdown("<style>div[data-testid='stPlotlyChart']{overflow-x:auto;}</style>",
            unsafe_allow_html=True)

SOURCES = {"cMD (curatedMetagenomicData)": "cmd",
           "HMC (Human Microbiome Compendium)": "hmc"}
if CMD_ONLY:
    # cMD is always offered; HMC only when reachable — in the cloud that means the
    # committed compact EDA artifact (assets/hmc_eda/), since the raw 739M
    # hmc_data/ is gitignored. Locally (raw present) HMC stays offered.
    SOURCES = {k: v for k, v in SOURCES.items()
               if v == "cmd" or io.hmc_available()}

ALPHA_METRICS = ["richness", "shannon", "simpson", "pielou"]


def _topn_slider(n_groups: int, key: str, default: int, label: str,
                 max_slider: int = 80):
    """Shared "Top N (by count)" slider + "All groups" toggle for every batch/group
    plot. Returns (n, is_all)."""
    c1, c2 = st.columns([4, 1])
    show_all = c2.checkbox("All groups", value=False, key=f"{key}_all",
                           help="Show every group; the plot scrolls horizontally.")
    if show_all or n_groups <= 2:
        return n_groups, True
    n = c1.slider(label, 1, min(n_groups, max_slider), min(default, n_groups),
                  key=f"{key}_topn")
    return n, n >= n_groups


def _scroll_width(n_shown: int, px_per: int = 46, base: int = 200,
                  threshold: int = 20):
    """Figure width that scrolls horizontally once a categorical axis has many
    groups (None = fill the container)."""
    return px_per * n_shown + base if n_shown > threshold else None


def grouped_x(values, key: str, default: int = 15, max_slider: int = 80):
    """Top-N control for a 'by group' categorical x-axis (e.g. study_name).

    Renders the shared slider + "All groups" toggle (ranked by sample count),
    buckets everything past the top-N into 'other', and returns
    ``(group_array, width)`` — ``width`` sizes the figure for horizontal scrolling
    once there are many groups (``None`` = fill the container as usual). Replaces
    the old hard-coded head(15)+'other' so you can dial N up or scroll across ALL
    batches.
    """
    vals = pd.Series(values).astype("string").fillna("NA")
    ranked = vals.value_counts()
    n_groups = int(ranked.size)
    n, is_all = _topn_slider(n_groups, key, default,
                             "Top N groups (by sample count)", max_slider)
    keep = set(ranked.index[:n])
    bucket = not is_all and n < n_groups
    out = (vals.where(vals.isin(keep), "other") if bucket else vals).astype(str).values
    return out, _scroll_width(int(pd.unique(out).size))


def show_box(fig, width):
    """Render a 'by group' figure: explicit wide width + horizontal scroll when
    there are many groups (width set), else fill the container."""
    if width:
        fig.update_layout(width=width)
    st.plotly_chart(fig, use_container_width=(width is None))


def grouped_box(df: pd.DataFrame, y: str, title: str):
    """Boxplot with per-group sample count in hover."""
    plot_df = df.copy()
    plot_df["n"] = plot_df.groupby("group")["group"].transform("size").astype(int)
    fig = px.box(plot_df, x="group", y=y, points=False, custom_data=["n"],
                 title=title)
    fig.update_traces(
        hovertemplate=f"group=%{{x}}<br>{y}=%{{y}}<br>n=%{{customdata[0]}}"
                      "<extra></extra>")
    return fig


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


def df_for_color(meta: pd.DataFrame, col: str) -> pd.Series:
    return meta[col].astype("string").fillna("NA")


def multi_group_values(meta: pd.DataFrame, cols: list[str], sep: str = " | ") -> pd.Series:
    """Combine >=1 categorical columns into one composite group label per row
    — lets a 'Group by' control split on more than one variable at once, e.g.
    ['country', 'disease'] -> 'country=USA | disease=IBD'. A single column is
    returned as its plain values (unprefixed), matching the prior single-
    column 'Group by' display."""
    if len(cols) == 1:
        return df_for_color(meta, cols[0])
    combo = None
    for c in cols:
        part = f"{c}=" + df_for_color(meta, c)
        combo = part if combo is None else combo + sep + part
    return combo


def multi_color_labels(md: pd.DataFrame, cols, src: str, n: int,
                       sep: str = " | ") -> "np.ndarray":
    """Per-row colour labels for a (possibly multi-variable) 'Colour by' selection.
    'real vs generated' -> data source ``src``; 'batch' -> batch_label; anything
    else is a metadata column. Only-source (or empty) gives every row ``src``;
    multiple metadata columns are composited via :func:`multi_group_values`."""
    md_cols = ["batch_label" if c == "batch" else c
               for c in (cols or []) if c != "real vs generated"]
    md_cols = [c for c in md_cols if c in md.columns]
    if not md_cols:
        return np.repeat(src, n)
    if len(md) == 0:
        return np.array([], dtype=object)
    return multi_group_values(md, md_cols, sep).astype("string").fillna("NA").values


def download_filter_spec(key: str, spec: dict) -> None:
    """Download the active filter controls as a small JSON artifact."""
    st.download_button(
        "Download filter JSON",
        data=json.dumps(spec, indent=2, sort_keys=True),
        file_name=f"{key}_filters.json",
        mime="application/json",
        key=f"{key}_download_filters",
    )


def batch_level_mask(meta: pd.DataFrame, batch_col: str, presence_filters,
                     disease_col: str | None = None,
                     min_batch_n: int = 0, combine: str = "AND") -> np.ndarray:
    """Rows whose batch satisfies the batch-level presence filters, combined
    with either AND (batch must satisfy EVERY filter) or OR (ANY filter is
    enough) — e.g. AND for "batches with an IBD sample" AND "batches with a
    USA sample"; OR for "batches with an IBD sample" OR "batches with a T2D
    sample". Within one filter, matching ANY of its picked values is always
    enough (that OR is separate from the cross-filter ``combine`` choice).

    ``presence_filters`` is a list of ``{"col": str, "vals": Sequence[str]}``
    dicts; a filter whose column equals ``disease_col`` matches via the
    multi-label one-hot (disease tokens), any other column via exact value
    match. ``min_batch_n`` is always an unconditional AND (a floor, not part
    of the OR group).
    """
    if batch_col not in meta.columns:
        return np.ones(len(meta), dtype=bool)
    base = np.ones(len(meta), dtype=bool)
    if min_batch_n and min_batch_n > 0:
        counts = meta[batch_col].astype(str).value_counts()
        eligible = set(counts[counts >= int(min_batch_n)].index)
        base &= meta[batch_col].astype(str).isin(eligible).values

    active = [f for f in (presence_filters or ())
             if f.get("col") and f.get("col") != "(none)" and f.get("vals")]
    if not active:
        return base

    per_filter = []
    for f in active:
        col, vals = f["col"], f["vals"]
        if col not in meta.columns:
            per_filter.append(np.zeros(len(meta), dtype=bool))
            continue
        if col == disease_col:
            oh = io.multilabel_onehot(meta[col])
            cols = [c for c in vals if c in oh.columns]
            hit = (oh[cols].any(axis=1).values if cols
                   else np.zeros(len(meta), dtype=bool))
        else:
            hit = meta[col].astype("string").fillna("NA").isin(set(vals)).values
        eligible = set(meta.loc[hit, batch_col].astype(str)) if hit.any() else set()
        per_filter.append(meta[batch_col].astype(str).isin(eligible).values)

    combined = (np.any(per_filter, axis=0) if combine == "OR"
               else np.all(per_filter, axis=0))
    return base & combined


def batch_presence_controls(meta: pd.DataFrame, batch_col: str, cat_cols: list[str],
                            disease_col: str | None, key: str
                            ) -> tuple[list[dict], int, str]:
    """UI spec for keeping all rows from batches containing chosen characteristics.

    Supports an arbitrary number of (column, values) filters, combined with
    either AND (batch must satisfy every filter — e.g. "an IBD sample" AND "a
    sample from country USA") or OR (any filter is enough — "an IBD sample" OR
    "a T2D sample"), picked once for the whole filter set. Rows/dicts are
    added/removed with the buttons below; every filter's widget keys live
    under the ``{key}_bf_`` prefix so :func:`preset_controls` can
    snapshot/restore the whole dynamic list (incl. the AND/OR choice) via that
    prefix. Returns (filters, min_n, combine); filters = list of
    {"col": str, "vals": tuple[str, ...]}, combine = "AND" | "OR".
    """
    min_n = st.number_input("Minimum samples per batch", min_value=0, value=0,
                            step=1,
                            key=f"{key}_batch_min_n",
                            help="Keep only batches with at least this many "
                                 "observations. Set to 0 to disable.")
    ids_key, counter_key = f"{key}_bf_ids", f"{key}_bf_counter"
    if ids_key not in st.session_state:
        st.session_state[ids_key] = [0]
        st.session_state[counter_key] = 1

    c_lab, c_combine = st.columns([4, 1])
    c_lab.caption("Keep batches containing...")
    combine = c_combine.radio(
        "Combine with", ["AND", "OR"], key=f"{key}_bf_combine", horizontal=True,
        label_visibility="collapsed",
        help="AND = a batch must satisfy EVERY filter below. OR = satisfying "
             "ANY ONE filter is enough. Only matters with ≥2 filters.")
    filters: list[dict] = []
    for rid in list(st.session_state[ids_key]):
        c1, c2, c3 = st.columns([2, 3, 1])
        pcol = c1.selectbox("Column", ["(none)"] + cat_cols,
                            key=f"{key}_bf_col_{rid}")
        pvals: list[str] = []
        if pcol != "(none)":
            if pcol == disease_col:
                oh = io.multilabel_onehot(meta[pcol])
                pvals = c2.multiselect(f"Batches with any {pcol}", list(oh.columns),
                                       key=f"{key}_bf_vals_{rid}")
            else:
                uniq = sorted(meta[pcol].astype("string").fillna("NA").unique())
                pvals = c2.multiselect(f"Batches with any {pcol} value", uniq,
                                       key=f"{key}_bf_vals_{rid}")
            filters.append({"col": pcol, "vals": tuple(pvals)})
        if c3.button("Remove", key=f"{key}_bf_rm_{rid}",
                     disabled=len(st.session_state[ids_key]) <= 1):
            st.session_state[ids_key].remove(rid)
            st.rerun()
    if st.button("+ Add filter", key=f"{key}_bf_add"):
        st.session_state[ids_key].append(st.session_state[counter_key])
        st.session_state[counter_key] += 1
        st.rerun()
    return filters, int(min_n), combine


def richness_range_control(rich: np.ndarray, key: str):
    """A 'keep richness in range' slider, bounded to the data's actual
    min/max richness. Returns (lo, hi); degenerates to a disabled no-op
    display when every sample has the same richness."""
    rmin, rmax = int(rich.min()), int(rich.max())
    if rmax > rmin:
        return st.slider("Keep richness in range (# non-zero taxa)",
                         rmin, rmax, (rmin, rmax), key=f"{key}_rich_range")
    st.caption(f"Richness — all samples: {rmin} (no range to filter).")
    return rmin, rmax


def filter_controls(ds: dict, props: pd.DataFrame, meta: pd.DataFrame, key: str,
                    expanded: bool = False) -> np.ndarray:
    """Metadata column/value + disease one-hot + richness filter expander ->
    boolean keep mask.

    Mirrors the filter UI already used on the Beta-diversity page so every plot
    on a page can be restricted to the same subset of samples. ``expanded`` opens
    the expander by default (used on Data EDA so the filters are obviously there).
    """
    disease_col = ds.get("disease_col")
    oh_full = io.multilabel_onehot(meta[disease_col]) if disease_col else None
    rich = diversity.richness(props.values)
    with st.expander("Filters", expanded=expanded):
        fcol = st.selectbox("Filter by metadata column", ["(none)"] + ds["cat_cols"],
                            key=f"{key}_filter_col")
        fvals = []
        if fcol != "(none)":
            uniq = sorted(meta[fcol].astype("string").fillna("NA").unique())
            fvals = st.multiselect(f"Keep {fcol} values (empty = all)", uniq,
                                   key=f"{key}_filter_vals")
        sel_dis = []
        if disease_col:
            sel_dis = st.multiselect(
                f"Diseases — one-hot OR (col '{disease_col}')", list(oh_full.columns),
                key=f"{key}_filter_dis")
        r_lo, r_hi = richness_range_control(rich, key)
        st.markdown("**Batch-level presence**")
        presence_filters, min_batch_n, combine = batch_presence_controls(
            meta, ds["batch_col"], ds["cat_cols"], disease_col, key)
        download_filter_spec(f"{key}_model_free", {
            "kind": "model_free",
            "dataset": ds.get("name"),
            "batch_col": ds["batch_col"],
            "row_filter_col": fcol,
            "row_filter_vals": list(fvals),
            "row_filter_diseases": list(sel_dis),
            "richness_range": [int(r_lo), int(r_hi)],
            "batch_presence_filters": [
                {"col": f["col"], "vals": list(f["vals"])} for f in presence_filters],
            "batch_presence_combine": combine,
            "batch_min_n": int(min_batch_n),
        })
    keep = np.ones(len(meta), dtype=bool)
    if fcol != "(none)" and fvals:
        keep &= meta[fcol].astype("string").fillna("NA").isin(set(fvals)).values
    if sel_dis:
        keep &= oh_full[sel_dis].any(axis=1).values
    keep &= (rich >= r_lo) & (rich <= r_hi)
    keep &= batch_level_mask(meta, ds["batch_col"], presence_filters, disease_col,
                             min_batch_n, combine)
    return keep


def model_filter_spec(ref: str, key: str, batch_ids=None) -> dict:
    """Filter expander over the cohort metadata for the Real-vs-models tabs.

    Returns a ``{filter_col, filter_vals, filter_dis, richness_range,
    batch_filters, batch_min_n}`` dict (all hashable) to splat into the cached
    :func:`models.real_pooled` / :func:`models.gen_pooled`, so the comparison
    — and the generation, matched per batch — is restricted to the filtered
    real samples. Same column/value + disease-one-hot + richness UI as
    :func:`filter_controls`, but read from the model cohort's own metadata.
    ``batch_filters`` is a hashable ``tuple[tuple[str, tuple[str, ...]], ...]``
    of (column, values) pairs, ANDed together (see
    :func:`batch_presence_controls` / :func:`models._cohort_mask`).

    ``batch_ids`` restricts the value/disease *options* to the batches actually being
    plotted (the top-N), so e.g. the study_name picker only lists included studies.
    """
    md = models.cohort_metadata(ref)
    if batch_ids is not None and "batch_idx" in md.columns:
        md = md[md["batch_idx"].isin({int(b) for b in batch_ids})]
    cat_cols = [c for c in (io.CMD_CAT_COLS + io.HMC_CAT_COLS) if c in md.columns]
    disease_col = "disease" if "disease" in md.columns else None
    oh = io.multilabel_onehot(md[disease_col]) if disease_col else None
    rich = models.cohort_richness(ref)
    with st.expander("Filters (real cohort; generation matches the filtered "
                     "per-batch counts)", expanded=False):
        fcol = st.selectbox("Filter by metadata column", ["(none)"] + cat_cols,
                            key=f"{key}_mfcol")
        fvals = []
        if fcol != "(none)":
            uniq = sorted(md[fcol].astype("string").fillna("NA").unique())
            fvals = st.multiselect(f"Keep {fcol} values (empty = all)", uniq,
                                   key=f"{key}_mfvals")
        sel_dis = []
        if disease_col:
            sel_dis = st.multiselect(
                f"Diseases — one-hot OR (col '{disease_col}')", list(oh.columns),
                key=f"{key}_mfdis")
        r_lo, r_hi = richness_range_control(rich, f"{key}_mf")
        st.markdown("**Batch-level presence**")
        presence_filters, min_batch_n, combine = batch_presence_controls(
            md, "batch_label" if "batch_label" in md.columns else "batch_idx",
            cat_cols, disease_col, f"{key}_mf")
        spec = {
            "kind": "model_overlay",
            "ref_run": ref,
            "batch_ids": [int(b) for b in batch_ids] if batch_ids is not None else None,
            "row_filter_col": fcol,
            "row_filter_vals": list(fvals),
            "row_filter_diseases": list(sel_dis),
            "richness_range": [int(r_lo), int(r_hi)],
            "batch_presence_filters": [
                {"col": f["col"], "vals": list(f["vals"])} for f in presence_filters],
            "batch_presence_combine": combine,
            "batch_min_n": int(min_batch_n),
        }
        download_filter_spec(f"{key}_modeled", spec)
    batch_filters = tuple((f["col"], tuple(f["vals"])) for f in presence_filters)
    return dict(filter_col=fcol, filter_vals=tuple(fvals),
                filter_dis=tuple(sel_dis),
                richness_range=(int(r_lo), int(r_hi)),
                batch_filters=batch_filters, batch_filters_combine=combine,
                batch_min_n=int(min_batch_n))


def preset_controls(source: str, key: str, widget_keys: list[str],
                    prefixes: tuple[str, ...] = ()) -> None:
    """Save / load / delete a named, on-disk filter preset for this page.

    A preset snapshots the current value of every ``widget_keys`` entry in
    ``st.session_state`` (whatever this page's filter + batch-selection widgets
    use), PLUS every session_state key starting with any of ``prefixes`` — the
    latter covers the batch-presence filter rows added by
    :func:`batch_presence_controls`, whose widget keys (``{key}_bf_*``) are
    dynamic (one per added/removed filter, so they can't be listed statically).
    Restores them verbatim on load. Presets are scoped to ``source`` (cmd/hmc
    have different filter columns/values, so they don't mix).

    Must be called BEFORE the widgets in ``widget_keys`` are instantiated this
    run, so a "Load" can seed their session_state in time for the rerun it
    triggers to pick up (Streamlit only honours a widget's own ``value=``/
    ``default=`` when no session_state entry yet exists for its key).
    """
    names = filters.list_presets(source)
    with st.expander("💾 Saved filters", expanded=False):
        c1, c2, c3 = st.columns([2, 1, 1])
        pick = c1.selectbox("Load a saved filter", ["(none)"] + names,
                            key=f"{key}_preset_pick")
        if c2.button("Load", key=f"{key}_preset_load", disabled=pick == "(none)"):
            for k, v in filters.load_preset(source, pick).items():
                st.session_state[k] = v
            st.rerun()
        if c3.button("Delete", key=f"{key}_preset_del", disabled=pick == "(none)"):
            filters.delete_preset(source, pick)
            st.rerun()
        nc1, nc2 = st.columns([3, 1])
        new_name = nc1.text_input("Save current filters as", key=f"{key}_preset_name")
        if nc2.button("Save", key=f"{key}_preset_save") and new_name.strip():
            spec = {wk: st.session_state[wk] for wk in widget_keys
                    if wk in st.session_state}
            for pfx in prefixes:
                spec.update({k: v for k, v in st.session_state.items()
                            if k.startswith(pfx)})
            filters.save_preset(source, new_name.strip(), spec)
            st.success(f"Saved **{new_name.strip()}** ({len(spec)} settings).")
            st.rerun()


def quant_columns(ds: dict, meta: pd.DataFrame) -> list[str]:
    """Numeric columns for the bundle, recomputed defensively.

    A dataset bundle cached by an *older* Streamlit session may predate the
    ``num_cols`` field; falling back to ``io.numeric_columns(meta)`` means the
    Quantitative-variables panel is never empty when the metadata clearly has
    numeric columns (the stale-cache bug).
    """
    return ds.get("num_cols") or io.numeric_columns(meta)


# ── Section: Data EDA ─────────────────────────────────────────────────────────
def page_eda():
    st.header("Data EDA")
    source, opts, ds = dataset_controls("eda")
    props, meta = ds["props"], ds["meta"]

    keep = filter_controls(ds, props, meta, "eda", expanded=True)
    if not keep.all():
        props, meta = props[keep], meta[keep]
    if len(props) == 0:
        st.warning("No samples for the current filter selection.")
        return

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
        counts = io.multilabel_onehot(meta[col]).sum(0).sort_values(ascending=False)
        kind = "one-hot, "
    else:
        counts = df_for_color(meta, col).value_counts()
        kind = ""
    n, is_all = _topn_slider(int(counts.size), "eda_cat", 30,
                             "Top N categories (by count)", max_slider=150)
    vc = counts.head(n)
    width = _scroll_width(int(vc.size), px_per=38, threshold=25)
    span = "all" if is_all else f"top {len(vc)}"
    fig = px.bar(x=vc.index.astype(str), y=vc.values,
                 labels={"x": col, "y": "samples"},
                 title=f"Samples per {col} ({kind}{span})")
    show_box(fig, width)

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

    # alpha diversity is needed for the quantitative-vs-alpha scatter below.
    alpha = diversity.alpha_diversity(props.values)

    st.subheader("Quantitative variables")
    num_cols = quant_columns(ds, meta)
    if not num_cols:
        st.info("No quantitative metadata columns detected for this source.")
    else:
        ncol = st.selectbox("Numeric column", num_cols, key="eda_num")
        vals = pd.to_numeric(meta[ncol], errors="coerce")
        valid = vals.dropna()
        if valid.empty:
            st.info(f"`{ncol}` has no numeric values after coercion.")
        else:
            pos = valid[valid > 0]
            spread = (valid.min() >= 0 and len(pos) > 0
                      and valid.max() / max(pos.min(), 1e-9) > 1e3)
            m1, m2, m3, m4, m5, m6 = st.columns(6)
            m1.metric("n", f"{valid.size:,}")
            m2.metric("missing", f"{(1 - valid.size / len(vals)) * 100:.0f}%")
            m3.metric("mean", f"{valid.mean():.2f}")
            m4.metric("median", f"{valid.median():.2f}")
            m5.metric("std", f"{valid.std():.2f}")
            m6.metric("range", f"{valid.min():.2g} – {valid.max():.2g}")

            cset1, cset2 = st.columns(2)
            log_x = cset1.checkbox("Log-scale value axis", value=bool(spread),
                                   key="eda_num_log")
            ngrp_cols = cset2.multiselect(
                "Split distribution by (pick ≥1; multiple = combined groups)",
                ds["cat_cols"], key="eda_num_grp")

            df = pd.DataFrame({ncol: vals.values})
            if ngrp_cols:
                n_label = " x ".join(ngrp_cols)
                df["group"], width = grouped_x(
                    multi_group_values(meta, ngrp_cols).values, "eda_num_grp")
                df = df.dropna(subset=[ncol])
                fig = grouped_box(df, ncol, f"{ncol} by {n_label}")
                fig.update_xaxes(categoryorder="median descending")
                if log_x:
                    fig.update_yaxes(type="log")
                show_box(fig, width)
            else:
                df = df.dropna(subset=[ncol])
                fig = px.histogram(df, x=ncol, nbins=50,
                                   title=f"{ncol} distribution", marginal="box")
                if log_x:
                    fig.update_xaxes(type="log")
                st.plotly_chart(fig, use_container_width=True)

            st.markdown(f"**Relationship: {ncol} vs alpha diversity**")
            ametric = st.selectbox("Diversity metric", ALPHA_METRICS,
                                   key="eda_num_alpha")
            sc = pd.DataFrame({ncol: vals.values,
                               ametric: alpha[ametric].values}).dropna()
            if len(sc) < 3:
                st.info("Too few paired observations for a scatter.")
            else:
                r = float(sc[ncol].corr(sc[ametric]))
                disp = sc.sample(5000, random_state=0) if len(sc) > 5000 else sc
                fig2 = px.scatter(disp, x=ncol, y=ametric, opacity=0.35,
                                  title=f"{ametric} vs {ncol}  "
                                        f"(Pearson r = {r:.2f}, n = {len(sc):,})")
                coef = np.polyfit(sc[ncol].to_numpy(), sc[ametric].to_numpy(), 1)
                xs = np.linspace(sc[ncol].min(), sc[ncol].max(), 50)
                fig2.add_scatter(x=xs, y=coef[0] * xs + coef[1], mode="lines",
                                 name="OLS fit", line=dict(color="crimson"))
                if log_x:
                    fig2.update_xaxes(type="log")
                st.plotly_chart(fig2, use_container_width=True)


# ── model-comparison controls (shared by Alpha + Beta tabs) ───────────────────
def model_comparison_controls(key: str):
    """Pick a reference cohort + models to overlay. Returns dict or None."""
    if not models.torch_available():
        st.info("Model overlays need **torch**, the model package, and the "
                "`outputs/` checkpoints — install torch to enable them.")
        return None
    if st.button("🔄 Rescan checkpoints", key=f"{key}_rescan",
                 help="Pick up models trained since the dashboard loaded (the run "
                      "list is cached)."):
        models.clear_run_caches()
        st.rerun()
    runs_meta = models.find_model_runs()
    if not runs_meta:
        st.info("No trained checkpoints (best_model.pt) found under `outputs/`.")
        return None

    # group runs by (source, K) so only same-cohort models can be compared.
    by_cohort: dict[tuple, list[dict]] = {}
    for r in runs_meta:
        by_cohort.setdefault((r["source"], r["K"]), []).append(r)
    cohort_keys = sorted(by_cohort, key=lambda k: (-len(by_cohort[k]), str(k)))
    clabels = {f"{k[0]}  ·  K={k[1]}  ({len(by_cohort[k])} runs)": k
               for k in cohort_keys}
    clabel = st.selectbox("Cohort (source · taxa K)", list(clabels), key=f"{key}_cohort")
    cohort = by_cohort[clabels[clabel]]
    name2run = {r["name"]: r for r in cohort}

    picked = st.multiselect(
        "Models to overlay vs real", list(name2run),
        default=[], key=f"{key}_models",
        format_func=lambda n: (f"{n}  [{models.nice_name(name2run[n]['model_type'])}]"
                                f"  ·  trained {name2run[n]['trained_at']}"))
    if not picked:
        st.caption("Select ≥1 model to generate samples and overlay against real "
                   "(generation runs on demand; the first build of the cohort "
                   "bundle takes ~30 s, then it's cached).")
        return None

    ref = name2run[picked[0]]["path"]   # reference cohort = first picked model
    sort_opts = models.batch_sort_options(ref)

    c0, c1, c2, c3, c4 = st.columns(5)
    sort_lab = c0.selectbox("Sort batches by", sort_opts, key=f"{key}_sortby",
                            help="Rank batches by size or (cMD only) how many "
                                 "non-healthy samples they contain, then take "
                                 "the top N below.")
    top_n = c1.slider("Top batches", 2, 16, 6, key=f"{key}_topn")
    min_batch_n = c2.number_input("Min batch n", min_value=0, value=0, step=1,
                                  key=f"{key}_top_batch_min_n",
                                  help="Only choose top batches with at least this "
                                       "many cohort samples. 0 disables this.")
    cap = c3.slider("Cap / batch", 50, 600, 300, 50, key=f"{key}_cap")
    seed = c4.number_input("Seed", 0, 9999, 0, key=f"{key}_seed")
    return dict(ref=ref, runs=[(n, name2run[n]) for n in picked],
                top_n=int(top_n), sort_by=io.BATCH_SORTS[sort_lab],
                batch_min_n=int(min_batch_n), cap=int(cap), seed=int(seed))


# ── Section: Alpha diversity ──────────────────────────────────────────────────
def page_alpha():
    st.header("Alpha diversity")
    tab_real, tab_models = ((st.container(), None) if MODEL_FREE else
                            st.tabs(["Real data (by group)", "Real vs models"]))

    with tab_real:
        source, opts, ds = dataset_controls("alpha")
        props, meta = ds["props"], ds["meta"]
        keep = filter_controls(ds, props, meta, "alpha")
        if not keep.all():
            props, meta = props[keep], meta[keep]
        if len(props) == 0:
            st.warning("No samples for the current filter selection.")
        else:
            alpha = diversity.alpha_diversity(props.values)
            metric = st.selectbox("Metric", ALPHA_METRICS, key="alpha_metric")
            grp_cols = st.multiselect(
                "Group by (pick ≥1; multiple = combined groups)", ds["cat_cols"],
                key="alpha_grp",
                help="Picking more than one column groups by their combination, "
                     "e.g. country x disease.")
            if grp_cols:
                alpha = alpha.copy()
                label = " x ".join(grp_cols)
                alpha["group"], width = grouped_x(
                    multi_group_values(meta, grp_cols).values, "alpha_grp")
                fig = grouped_box(alpha, metric, f"{metric} by {label}")
                fig.update_xaxes(categoryorder="median descending")
                show_box(fig, width)
            else:
                fig = px.histogram(alpha, x=metric, nbins=40,
                                   title=f"{metric} distribution")
                st.plotly_chart(fig, use_container_width=True)

    if tab_models is not None:
        with tab_models:
            _alpha_models()


def _alpha_models():
    st.caption("Generate batch-conditional samples from trained models and "
               "compare their per-sample alpha diversity to the real cohort.")
    cfg = model_comparison_controls("alpha")
    if not cfg:
        return
    batch_ids = tuple(b for b, _, _ in
                      models.top_batches(cfg["ref"], cfg["top_n"],
                                         cfg["sort_by"], cfg["batch_min_n"]))
    fkw = model_filter_spec(cfg["ref"], "alpha", batch_ids)
    preset_controls(models.run_source(cfg["ref"]), "alpha", [
        "alpha_sortby", "alpha_topn", "alpha_top_batch_min_n",
        "alpha_cap", "alpha_seed",
        "alpha_mfcol", "alpha_mfvals", "alpha_mfdis", "alpha_mf_rich_range",
        "alpha_mf_batch_min_n"], prefixes=("alpha_mf_bf_",))
    metric = st.selectbox("Metric", ALPHA_METRICS, key="alpha_cmp_metric")
    try:
        real_c, _, _ = models.real_pooled(cfg["ref"], batch_ids, cfg["cap"],
                                          cfg["seed"], **fkw)
        real_a = diversity.alpha_diversity(real_c)[metric].values
        series = {"real": real_a}
        for name, meta in cfg["runs"]:
            gen_c = models.gen_pooled(meta["path"], cfg["ref"], batch_ids,
                                      cfg["cap"], cfg["seed"], **fkw)
            series[f"{name} [{models.nice_name(meta['model_type'])}]"] = \
                diversity.alpha_diversity(gen_c)[metric].values
    except Exception as e:  # noqa: BLE001
        st.error(f"Generation failed: {e}")
        return

    disp = st.radio("Display", ["Overlay (same plot)", "Separate plots"],
                   horizontal=True, key="alpha_cmp_layout")
    if disp.startswith("Overlay"):
        fig = go.Figure()
        for i, (lab, vals) in enumerate(series.items()):
            is_real = lab == "real"
            fig.add_trace(go.Histogram(
                x=vals, name=lab, histnorm="probability density",
                opacity=0.55 if is_real else 0.45, nbinsx=40,
                marker_color=models.REAL_COLOR if is_real else None))
        fig.update_layout(barmode="overlay", title=f"{metric}: real vs generated",
                          xaxis_title=metric, yaxis_title="density")
    else:
        from plotly.subplots import make_subplots
        labels = list(series)
        fig = make_subplots(rows=len(labels), cols=1, subplot_titles=labels,
                            shared_xaxes=True)
        for i, lab in enumerate(labels, start=1):
            is_real = lab == "real"
            fig.add_trace(go.Histogram(
                x=series[lab], histnorm="probability density", nbinsx=40,
                marker_color=models.REAL_COLOR if is_real else None,
                showlegend=False), row=i, col=1)
        fig.update_layout(title=f"{metric}: real vs generated (separate)",
                          height=240 * len(labels))
    st.plotly_chart(fig, use_container_width=True)

    # summary table: mean ± KS statistic vs real
    from scipy.stats import ks_2samp
    rows = []
    for lab, vals in series.items():
        ks = (ks_2samp(real_a, vals).statistic if lab != "real" else 0.0)
        rows.append(dict(series=lab, mean=np.mean(vals), std=np.std(vals),
                         **{"KS vs real (↓)": ks}))
    st.dataframe(pd.DataFrame(rows).set_index("series"),
                 use_container_width=True)


# ── Section: Sparsity (zero-structure) ────────────────────────────────────────
def page_sparsity():
    st.header("Sparsity (zero-structure fidelity)")
    tab_real, tab_models = ((st.container(), None) if MODEL_FREE else
                            st.tabs(["Real data (by group)", "Real vs models"]))

    with tab_real:
        source, opts, ds = dataset_controls("sparsity")
        props, meta = ds["props"], ds["meta"]
        keep = filter_controls(ds, props, meta, "sparsity")
        if not keep.all():
            props, meta = props[keep], meta[keep]
        if len(props) == 0:
            st.warning("No samples for the current filter selection.")
            return

        counts = props.values
        zero_frac = (counts == 0).mean(1)
        richness = (counts > 0).sum(1)
        df = pd.DataFrame({"zero_fraction": zero_frac, "richness": richness})
        grp_cols = st.multiselect(
            "Group by (pick ≥1; multiple = combined groups)", ds["cat_cols"],
            key="sparsity_grp",
            help="Picking more than one column groups by their combination, "
                 "e.g. country x disease.")
        if grp_cols:
            label = " x ".join(grp_cols)
            df["group"], width = grouped_x(
                multi_group_values(meta, grp_cols).values, "sparsity_grp")
            fig1 = grouped_box(df, "zero_fraction",
                               f"Per-sample zero fraction by {label}")
            fig1.update_xaxes(categoryorder="median descending")
            fig2 = grouped_box(df, "richness",
                               f"Per-sample richness by {label}")
            fig2.update_xaxes(categoryorder="median descending")
            # stack full-width so each can be wide + horizontally scrollable
            show_box(fig1, width)
            show_box(fig2, width)
        else:
            fig1 = px.histogram(df, x="zero_fraction", nbins=40,
                                title="Per-sample zero fraction")
            fig2 = px.histogram(df, x="richness", nbins=40,
                                title="Per-sample richness")
            c1, c2 = st.columns(2)
            c1.plotly_chart(fig1, use_container_width=True)
            c2.plotly_chart(fig2, use_container_width=True)

        st.subheader("Per-taxon prevalence spectrum")
        prev = diversity.taxon_prevalence(counts)
        spec = pd.DataFrame({"rank": np.arange(1, len(prev) + 1),
                             "prevalence": np.sort(prev)[::-1]})
        st.plotly_chart(px.line(spec, x="rank", y="prevalence",
                                title="Prevalence spectrum (core → rare)"),
                        use_container_width=True)

    if tab_models is not None:
        with tab_models:
            _sparsity_models()


def _sparsity_models():
    st.caption("Generate batch-conditional samples and compare zero-structure "
               "— per-taxon detection rate, per-sample richness, overall "
               "sparsity — to the real cohort. Toggle the hurdle gate to see "
               "how much of the fidelity comes from it vs the decoder.")
    cfg = model_comparison_controls("sparsity")
    if not cfg:
        return
    batch_ids = tuple(b for b, _, _ in
                      models.top_batches(cfg["ref"], cfg["top_n"],
                                         cfg["sort_by"], cfg["batch_min_n"]))
    fkw = model_filter_spec(cfg["ref"], "sparsity", batch_ids)
    preset_controls(models.run_source(cfg["ref"]), "sparsity", [
        "sparsity_sortby", "sparsity_topn", "sparsity_top_batch_min_n",
        "sparsity_cap", "sparsity_seed",
        "sparsity_mfcol", "sparsity_mfvals", "sparsity_mfdis",
        "sparsity_mf_rich_range",
        "sparsity_mf_batch_min_n"], prefixes=("sparsity_mf_bf_",))
    gate_on = st.checkbox("Apply hurdle gate to generated samples", value=True,
                          key="sparsity_gate")
    try:
        real_c, _, _ = models.real_pooled(cfg["ref"], batch_ids, cfg["cap"],
                                          cfg["seed"], **fkw)
        sets = {"real": real_c}
        for name, meta in cfg["runs"]:
            gen_c = models.gen_pooled(meta["path"], cfg["ref"], batch_ids,
                                      cfg["cap"], cfg["seed"], apply_gate=gate_on,
                                      **fkw)
            sets[f"{name} [{models.nice_name(meta['model_type'])}]"] = gen_c
    except Exception as e:  # noqa: BLE001
        st.error(f"Generation failed: {e}")
        return

    summ = diversity.sparsity_summary(real_c, sets)
    st.dataframe(summ.set_index("dataset"), use_container_width=True)

    prev_real = diversity.taxon_prevalence(real_c)
    fig = go.Figure()
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines",
                    line=dict(color="gray", dash="dash"), showlegend=False)
    for name, C in sets.items():
        if name == "real":
            continue
        pv = diversity.taxon_prevalence(C)
        r = summ.set_index("dataset").loc[name, "prevalence_pearson"]
        fig.add_scatter(x=prev_real, y=pv, mode="markers", opacity=0.6,
                        name=f"{name} (r={r:.3f})")
    fig.update_layout(title="Per-taxon detection rate vs real",
                      xaxis_title="real prevalence",
                      yaxis_title="generated prevalence")
    st.plotly_chart(fig, use_container_width=True)

    disp = st.radio("Display", ["Overlay (same plot)", "Separate plots"],
                   horizontal=True, key="sparsity_cmp_layout")
    prevs = {name: diversity.taxon_prevalence(C) for name, C in sets.items()}
    if disp.startswith("Overlay"):
        fig2 = go.Figure()
        for name, pv in prevs.items():
            fig2.add_scatter(y=np.sort(pv)[::-1], mode="lines", name=name)
        fig2.update_layout(title="Prevalence spectrum (core → rare)",
                           xaxis_title="taxon rank", yaxis_title="prevalence")
    else:
        from plotly.subplots import make_subplots
        others = [n for n in prevs if n != "real"]
        fig2 = make_subplots(rows=max(len(others), 1), cols=1,
                             subplot_titles=others, shared_xaxes=True)
        for i, name in enumerate(others, start=1):
            fig2.add_trace(go.Scatter(
                y=np.sort(prevs["real"])[::-1], mode="lines", name="real",
                line=dict(color=models.REAL_COLOR, dash="dash"),
                showlegend=(i == 1)), row=i, col=1)
            fig2.add_trace(go.Scatter(
                y=np.sort(prevs[name])[::-1], mode="lines", name=name,
                showlegend=False), row=i, col=1)
        fig2.update_layout(title="Prevalence spectrum (core → rare) — separate "
                                 "(dashed = real)", height=240 * max(len(others), 1))
    st.plotly_chart(fig2, use_container_width=True)

    richness = {name: (np.asarray(C) > 0).sum(1) for name, C in sets.items()}
    if disp.startswith("Overlay"):
        fig3 = go.Figure()
        for name, rich in richness.items():
            fig3.add_trace(go.Violin(y=rich, name=name, box_visible=True,
                                     meanline_visible=True))
        fig3.update_layout(title="Per-sample richness (#non-zero taxa)",
                           yaxis_title="richness")
    else:
        from plotly.subplots import make_subplots
        labels = list(richness)
        fig3 = make_subplots(rows=len(labels), cols=1, subplot_titles=labels,
                             shared_xaxes=True)
        for i, name in enumerate(labels, start=1):
            fig3.add_trace(go.Violin(y=richness[name], name=name,
                                     box_visible=True, meanline_visible=True,
                                     showlegend=False), row=i, col=1)
        fig3.update_layout(title="Per-sample richness (#non-zero taxa) — separate",
                           height=240 * len(labels))
    st.plotly_chart(fig3, use_container_width=True)


# ── Section: Beta diversity ───────────────────────────────────────────────────
def _dist(props: np.ndarray, name: str) -> np.ndarray:
    return diversity.DISTANCES[name](props)


def _root_pcoa_coords(root_values: np.ndarray, display_idx: np.ndarray,
                      cap: int, seed: int, metric: str) -> tuple[np.ndarray, np.ndarray]:
    """PCoA on a capped root matrix, returning coordinates for display rows."""
    display_idx = np.asarray(display_idx, dtype=int)
    if len(display_idx) == 0:
        return np.zeros((0, 2)), np.zeros(2)
    if len(display_idx) > cap:
        raise ValueError("display_idx must be capped before root PCoA")
    rng = np.random.default_rng(seed)
    root_n = len(root_values)
    room = max(0, cap - len(display_idx))
    extra_pool = np.setdiff1d(np.arange(root_n), display_idx, assume_unique=False)
    if len(extra_pool) > room:
        extra_pool = rng.choice(extra_pool, room, replace=False)
    root_idx = np.concatenate([display_idx, extra_pool])
    coords, frac = diversity.pcoa(_dist(root_values[root_idx], metric))
    pos = {int(row): i for i, row in enumerate(root_idx)}
    return coords[[pos[int(row)] for row in display_idx]], frac


def shade_hue_control(container, choices, active, key):
    """Pick a HUE column for shade-colouring (hue = group, the 'Colour by'
    variable is then drawn as lightness shades within each hue). Generalises the
    old batch-only "Shade by batch" toggle to ANY categorical column.

    ``choices`` lists selectable hue labels; the active Colour-by value is
    excluded (can't hue and shade by the same variable). Returns the chosen label,
    or None for '(none)'.
    """
    opts = ["(none)"] + [c for c in choices if c and c != active]
    if len(opts) == 1:
        return None
    pick = container.selectbox(
        "Shade: hue group", opts, index=0, key=key,
        help="Hue = every value of this column; the 'Colour by' variable becomes "
             "lightness shades within each hue, so each group stays one colour "
             "family. Pick 'batch' for the classic study shading, or any other "
             "categorical column (disease, country, …).")
    return None if pick == "(none)" else pick


def page_beta():
    st.header("Beta diversity (PCoA)")
    metric = st.radio("Distance", list(diversity.DISTANCES), horizontal=True,
                      key="beta_metric")
    tab_real, tab_models = ((st.container(), None) if MODEL_FREE else
                            st.tabs(["Real ordination (by batch)", "Real vs models"]))

    with tab_real:
        _beta_real(metric)
    if tab_models is not None:
        with tab_models:
            _beta_models(metric)


def _beta_real(metric: str):
    source, opts, ds = dataset_controls("beta")
    props, meta = ds["props"], ds["meta"]
    root_props, root_meta = props, meta
    batch_col = ds["batch_col"]
    disease_col = ds.get("disease_col")
    oh_full = io.multilabel_onehot(meta[disease_col]) if disease_col else None

    preset_controls(source, "beta_real", [
        "beta_batch_sortby", "beta_batch_topn", "beta_batches",
        "beta_filter_col", "beta_filter_vals", "beta_dis", "beta_rich_range",
        "beta_batch_min_n"], prefixes=("beta_bf_",))

    sort_opts = list(io.BATCH_SORTS) if disease_col else ["Batch size"]

    # Streamlit only honours a widget's `default=` the first time its key is
    # created — once st.session_state["beta_batches"] exists (incl. after a
    # preset load), moving the controls below would otherwise silently do
    # nothing. on_change re-seeds it, but only on actual user interaction with
    # these two widgets (programmatic session_state writes, e.g. preset Load,
    # don't trigger on_change, so loaded presets are never clobbered).
    # NB: must rank over ds["meta"] (the bundle's full, unfiltered metadata),
    # not the local `meta`/`props` below — those get reassigned to the
    # batch/filter-restricted subset further down, and on_change callbacks run
    # against the closure from the *previous* script run, so reading the local
    # `meta` here would rank against last run's already-filtered rows.
    def _resync_top_n_batches():
        lab = st.session_state["beta_batch_sortby"]
        n = st.session_state["beta_batch_topn"]
        r = io.rank_batches(ds["meta"], batch_col, disease_col, io.BATCH_SORTS[lab])
        st.session_state["beta_batches"] = r.index[:n].tolist()

    sc1, sc2 = st.columns(2)
    sort_lab = sc1.selectbox("Sort batches by", sort_opts, key="beta_batch_sortby",
                             on_change=_resync_top_n_batches,
                             help="Controls the order of the picker below and its "
                                  "default top-N selection.")
    default_n = sc2.slider("Default top N", 1, 16, 4, key="beta_batch_topn",
                           on_change=_resync_top_n_batches)
    ranked = io.rank_batches(meta, batch_col, disease_col, io.BATCH_SORTS[sort_lab])
    if "beta_batches" not in st.session_state:
        st.session_state["beta_batches"] = ranked.index[:default_n].tolist()
    chosen = st.multiselect(f"{batch_col}s (empty = all, capped)",
                            ranked.index.tolist(), key="beta_batches")

    rich = diversity.richness(props.values)
    with st.expander("More filters (metadata + disease one-hot)", expanded=False):
        fcol = st.selectbox("Filter by metadata column", ["(none)"] + ds["cat_cols"],
                            key="beta_filter_col")
        fvals = []
        if fcol != "(none)":
            uniq = sorted(meta[fcol].astype("string").fillna("NA").unique())
            fvals = st.multiselect(f"Keep {fcol} values (empty = all)", uniq,
                                   key="beta_filter_vals")
        sel_dis = []
        if disease_col:
            sel_dis = st.multiselect(
                f"Diseases — one-hot OR (col '{disease_col}')", list(oh_full.columns),
                key="beta_dis")
        r_lo, r_hi = richness_range_control(rich, "beta")
        st.markdown("**Batch-level presence**")
        presence_filters, min_batch_n, combine = batch_presence_controls(
            meta, batch_col, ds["cat_cols"], disease_col, "beta")
        download_filter_spec("beta_real_model_free", {
            "kind": "model_free_beta",
            "dataset": ds.get("name"),
            "batch_col": batch_col,
            "selected_batches": list(chosen),
            "row_filter_col": fcol,
            "row_filter_vals": list(fvals),
            "row_filter_diseases": list(sel_dis),
            "richness_range": [int(r_lo), int(r_hi)],
            "batch_presence_filters": [
                {"col": f["col"], "vals": list(f["vals"])} for f in presence_filters],
            "batch_presence_combine": combine,
            "batch_min_n": int(min_batch_n),
        })

    color_choices = [batch_col] + ds["cat_cols"]
    if disease_col:
        color_choices += ["disease (one-hot: highlight one)"]
    cb1, cb2 = st.columns([2, 1])
    color_by = cb1.multiselect("Colour by", color_choices, default=[batch_col],
                               key="beta_color",
                               help="Pick one OR MORE variables — multiple metadata "
                                    "columns are composited into one colour "
                                    "(e.g. country × disease).")
    onehot = any(str(c).startswith("disease (one-hot") for c in color_by)
    sel_cols = [c for c in color_by if not str(c).startswith("disease (one-hot")]
    highlight = None
    if onehot and disease_col:
        highlight = st.selectbox("Highlight disease", list(oh_full.columns),
                                 key="beta_hl")
    hue_col = (shade_hue_control(cb2, [batch_col] + ds["cat_cols"], sel_cols[0],
                                 "beta_shadehue") if len(sel_cols) == 1 else None)

    cc1, cc2 = st.columns(2)
    mode = cc1.radio("Layout", ["Combined (one ordination)",
                                "Separate (one panel per batch)"], horizontal=True,
                     key="beta_layout")
    cap = cc2.slider("Max samples (O(N²) distance)", 100, 2500, 800, 100,
                     key="beta_real_cap")
    basis_opts = ["Global filtered data", "Global root cohort"]
    if mode.startswith("Separate"):
        basis_opts.append("Separate per batch")
    pcoa_basis = st.radio(
        "PCoA basis",
        basis_opts,
        horizontal=True,
        key="beta_real_pcoa_basis",
        help="Filtered fits one PCoA on the plotted selection. Root fits on "
             "the broader root cohort before plot filters, while displaying "
             "only the plotted points. Separate recomputes PCoA per batch.")

    keep = np.ones(len(meta), dtype=bool)
    if chosen:
        keep &= meta[batch_col].astype(str).isin(set(chosen)).values
    if fcol != "(none)" and fvals:
        keep &= meta[fcol].astype("string").fillna("NA").isin(set(fvals)).values
    if sel_dis:
        keep &= oh_full[sel_dis].any(axis=1).values
    keep &= (rich >= r_lo) & (rich <= r_hi)
    keep &= batch_level_mask(meta, batch_col, presence_filters, disease_col,
                             min_batch_n, combine)
    display_idx = np.flatnonzero(keep)
    if len(display_idx) == 0:
        st.warning("No samples for the current selection.")
        return
    if len(display_idx) > cap:
        display_idx = np.random.default_rng(0).choice(display_idx, cap, replace=False)
    props, meta = root_props.iloc[display_idx], root_meta.iloc[display_idx]

    if highlight is not None:
        legend_name = highlight
        color = np.where(oh_full.loc[meta.index, highlight].values,
                         f"has {highlight}", f"no {highlight}")
    elif sel_cols:
        legend_name = " | ".join(sel_cols)
        color = multi_group_values(meta, sel_cols).astype("string").fillna("NA").values
    else:
        legend_name = "(none)"
        color = np.repeat("all", len(meta))

    if hue_col is not None:
        legend_col = f"{hue_col} · {legend_name}"
        plot_color, cmap, order = colors.batch_shade_colors(
            meta[hue_col].astype(str).values, color)
    else:
        legend_col, plot_color, cmap = legend_name, color, None
        order = io.grouped_category_order(color)
    scatter_kwargs = dict(category_orders={legend_col: order})
    scatter_kwargs["color_discrete_map"] = (
        cmap if cmap is not None else colors.stable_discrete_colors(plot_color))

    if mode.startswith("Combined"):
        if pcoa_basis == "Global root cohort":
            coords, frac = _root_pcoa_coords(root_props.values, display_idx, cap, 0, metric)
        else:
            coords, frac = diversity.pcoa(_dist(props.values, metric))
        plot = pd.DataFrame({"PCo1": coords[:, 0], "PCo2": coords[:, 1],
                             legend_col: plot_color})
        fig = px.scatter(plot, x="PCo1", y="PCo2", color=legend_col,
                         **scatter_kwargs,
                         title=f"PCoA ({metric}) — {len(plot)} samples",
                         labels={"PCo1": f"PCo1 ({frac[0]*100:.1f}%)",
                                 "PCo2": f"PCo2 ({frac[1]*100:.1f}%)"})
        fig.update_traces(marker=dict(size=6, opacity=0.75))
        st.plotly_chart(fig, use_container_width=True)
    else:
        bvals = meta[batch_col].astype(str).values
        frames = []
        if pcoa_basis == "Global root cohort":
            coords, _ = _root_pcoa_coords(root_props.values, display_idx, cap, 0, metric)
            for bv in pd.unique(bvals):
                m = bvals == bv
                if m.sum() < 3:
                    continue
                frames.append(pd.DataFrame({
                    "PCo1": coords[m, 0], "PCo2": coords[m, 1],
                    "batch": bv, legend_col: np.asarray(plot_color)[m]}))
        elif pcoa_basis.startswith("Global"):
            coords, _ = diversity.pcoa(_dist(props.values, metric))
            for bv in pd.unique(bvals):
                m = bvals == bv
                if m.sum() < 3:
                    continue
                frames.append(pd.DataFrame({
                    "PCo1": coords[m, 0], "PCo2": coords[m, 1],
                    "batch": bv, legend_col: np.asarray(plot_color)[m]}))
        else:
            for bv in pd.unique(bvals):
                m = bvals == bv
                if m.sum() < 3:
                    continue
                coords, _ = diversity.pcoa(_dist(props.values[m], metric))
                frames.append(pd.DataFrame({"PCo1": coords[:, 0], "PCo2": coords[:, 1],
                                            "batch": bv,
                                            legend_col: np.asarray(plot_color)[m]}))
        if not frames:
            st.warning("Each batch needs ≥3 samples for a panel.")
            return
        plot = pd.concat(frames, ignore_index=True)
        fig = px.scatter(plot, x="PCo1", y="PCo2", color=legend_col,
                         **scatter_kwargs,
                         facet_col="batch", facet_col_wrap=3,
                         title=f"Per-batch PCoA ({metric})")
        fig.update_traces(marker=dict(size=5, opacity=0.75))
        fig.update_yaxes(matches=None).update_xaxes(matches=None)
        st.plotly_chart(fig, use_container_width=True)


def _beta_models(metric: str):
    st.caption("Ordinate pooled real + generated samples; a small real↔gen gap "
               "(vs the within-real spread) means faithful structure. Generation is "
               "batch-conditional, so the learned batch effect is built into the "
               "generated samples — colour by **batch** to see it reproduced.")
    cfg = model_comparison_controls("beta")
    if not cfg:
        return
    batch_ids = tuple(b for b, _, _ in models.top_batches(
        cfg["ref"], cfg["top_n"], cfg["sort_by"], cfg["batch_min_n"]))
    fkw = model_filter_spec(cfg["ref"], "beta", batch_ids)
    preset_controls(models.run_source(cfg["ref"]), "beta_models", [
        "beta_sortby", "beta_topn", "beta_top_batch_min_n", "beta_cap", "beta_seed",
        "beta_mfcol", "beta_mfvals", "beta_mfdis", "beta_mf_rich_range",
        "beta_mf_batch_min_n"], prefixes=("beta_mf_bf_",))
    md_all = models.cohort_metadata(cfg["ref"])
    cat_cols = [c for c in (io.CMD_CAT_COLS + io.HMC_CAT_COLS) if c in md_all.columns]

    c1, c2 = st.columns(2)
    layout = c1.radio("Layout", ["Separate per model", "Combined (shared ordination)"],
                      key="beta_cmp_layout", horizontal=True,
                      help="Separate = one PCoA per model (axes not comparable across "
                           "panels). Combined = all models + real co-embedded in ONE "
                           "ordination so positions are directly comparable.")
    colour_by = c2.selectbox(
        "Colour points by", ["real vs generated", "batch"] + cat_cols,
        key="beta_cmp_colour",
        help="'batch' colours BOTH real and generated by their study (shows the "
             "batch effect is reproduced). A metadata column (disease, country, …) "
             "colours the real points; generated stay one series. Ignored in the "
             "Combined layout (which colours by model).")
    combined = layout.startswith("Combined")
    basis_opts = ["Global filtered data", "Global root cohort"]
    if not combined:
        basis_opts.append("Separate per model")
    pcoa_basis = st.radio(
        "PCoA basis",
        basis_opts,
        horizontal=True,
        key="beta_cmp_pcoa_basis",
        help="Filtered fits one PCoA on plotted real + generated samples. "
             "Root adds unfiltered root-cohort real/generated samples to the "
             "basis, while displaying only the plotted points. Separate "
             "recomputes PCoA inside each model panel.")
    is_batch = colour_by == "batch"
    by_attr = colour_by not in ("real vs generated",)
    hue_col = (shade_hue_control(st, ["batch"] + cat_cols, colour_by,
                                 "beta_cmp_shadehue")
               if (by_attr and not is_batch) else None)
    split = st.checkbox(
        "Show real and generated as separate panels (vs overlaid in one)",
        value=False, key="beta_cmp_split",
        help="Off = real + generated points share the same panel (current "
             "behaviour). On = each gets its own panel, so dense overlapping "
             "point clouds don't obscure each other.")

    rng = np.random.default_rng(cfg["seed"])
    REAL_MAX, GEN_MAX = (300, 200) if combined else (500, 500)   # bound O(N^2)/O(N^3)

    def _cap_cats(vals, k=15):
        top = set(pd.Series(vals).value_counts().head(k).index)
        return np.array([v if v in top else "other" for v in vals])

    # ── real ──────────────────────────────────────────────────────────────────
    try:
        real_c, _, _ = models.real_pooled(cfg["ref"], batch_ids, cfg["cap"],
                                          cfg["seed"], **fkw)
    except Exception as e:  # noqa: BLE001
        st.error(f"Could not sample the real cohort: {e}")
        return
    real_p = models.counts_to_props(real_c)
    ridx = np.arange(len(real_p))
    if len(real_p) > REAL_MAX:
        ridx = rng.choice(len(real_p), REAL_MAX, replace=False)
        real_p = real_p[ridx]
    if len(real_p) < 3:
        st.warning("No real samples for the current selection / filter.")
        return
    real_lab, dual_cmap, dual_order = None, None, None
    if is_batch or (by_attr and not combined):
        rm = models.real_meta_pooled(cfg["ref"], batch_ids, cfg["cap"], cfg["seed"], **fkw)
        col = "batch_label" if is_batch else colour_by
        real_raw = rm[col].astype("string").fillna("NA").values[ridx]
        real_lab = real_raw if is_batch else _cap_cats(real_raw)
        if hue_col is not None and by_attr and not is_batch:
            hue_src = "batch_label" if hue_col == "batch" else hue_col
            real_hue = _cap_cats(
                rm[hue_src].astype("string").fillna("NA").values[ridx])
            real_lab, dual_cmap, dual_order = colors.batch_shade_colors(
                real_hue, real_lab)

    # ── generate per model (subsample, optional batch labels) ───────────────────
    gens = []
    for name, meta in cfg["runs"]:
        lab = f"{Path(name).name} [{models.nice_name(meta['model_type'])}]"
        try:                                       # isolate models: one bad checkpoint
            gen_c = models.gen_pooled(meta["path"], cfg["ref"], batch_ids,
                                      cfg["cap"], cfg["seed"], **fkw)   # ≠ blank tab
        except Exception as e:  # noqa: BLE001
            st.warning(f"Skipped **{lab}** — generation failed: {e}")
            continue
        gen_p = models.counts_to_props(gen_c)
        if len(gen_p) < 3:
            st.warning(f"Skipped **{lab}** — too few generated samples.")
            continue
        g = min(len(gen_p), GEN_MAX)
        gi = rng.choice(len(gen_p), g, replace=False) if len(gen_p) > g else np.arange(len(gen_p))
        gb = None
        if is_batch:
            gb = models.gen_batch_labels(
                cfg["ref"], batch_ids, cfg["cap"], cfg["seed"], **fkw)[gi]
        gens.append((lab, gen_p[gi], gb))
    if not gens:
        st.warning("No model produced samples for the current selection.")
        return

    def _root_model_basis_coords():
        basis_parts = []
        try:
            root_real_c, _, _ = models.real_pooled(cfg["ref"], batch_ids, cfg["cap"],
                                                   cfg["seed"])
            root_real_p = models.counts_to_props(root_real_c)
            if len(root_real_p) > REAL_MAX:
                root_real_p = root_real_p[
                    rng.choice(len(root_real_p), REAL_MAX, replace=False)]
            if len(root_real_p):
                basis_parts.append(root_real_p)
        except Exception as e:  # noqa: BLE001
            st.warning(f"Could not add root real samples to the PCoA basis: {e}")
        for name, meta in cfg["runs"]:
            lab = f"{Path(name).name} [{models.nice_name(meta['model_type'])}]"
            try:
                root_gen_c = models.gen_pooled(meta["path"], cfg["ref"], batch_ids,
                                               cfg["cap"], cfg["seed"])
                root_gen_p = models.counts_to_props(root_gen_c)
                if len(root_gen_p) > GEN_MAX:
                    root_gen_p = root_gen_p[
                        rng.choice(len(root_gen_p), GEN_MAX, replace=False)]
                if len(root_gen_p):
                    basis_parts.append(root_gen_p)
            except Exception as e:  # noqa: BLE001
                st.warning(f"Could not add root generated samples for **{lab}**: {e}")
        display_parts = [real_p] + [gp for _, gp, _ in gens]
        coords_all, _ = diversity.pcoa(_dist(np.vstack(basis_parts + display_parts), metric))
        off = sum(len(p) for p in basis_parts)
        real_coords = coords_all[off:off + len(real_p)]
        off += len(real_p)
        gen_coords = {}
        for lab, gp, _ in gens:
            gen_coords[lab] = coords_all[off:off + len(gp)]
            off += len(gp)
        return real_coords, gen_coords

    # ── COMBINED: one shared ordination, coloured by source (or batch) ──────────
    if combined:
        parts = [("real", real_p, real_lab)] + gens
        stack = np.vstack([p for _, p, _ in parts])
        D = _dist(stack, metric)
        if pcoa_basis == "Global root cohort":
            real_coords, gen_coords = _root_model_basis_coords()
            coords = np.vstack([real_coords] + [gen_coords[lab] for lab, _, _ in gens])
        else:
            coords, _ = diversity.pcoa(D)
        source = sum(([nm] * len(p) for nm, p, _ in parts), [])
        df = {"PCo1": coords[:, 0], "PCo2": coords[:, 1], "source": source}
        if is_batch:                               # colour by batch, symbol by source
            df["batch"] = np.concatenate([real_lab] + [gb for _, _, gb in gens])
            fig = px.scatter(df, x="PCo1", y="PCo2", color="batch",
                             symbol=None if split else "source",
                             facet_row="source" if split else None,
                             category_orders={"batch": io.grouped_category_order(df["batch"])},
                             color_discrete_map=colors.stable_discrete_colors(df["batch"]),
                             title=f"PCoA ({metric}) — shared ordination, by batch")
        else:
            fig = px.scatter(df, x="PCo1", y="PCo2", color="source",
                             facet_row="source" if split else None,
                             color_discrete_map={"real": models.REAL_COLOR},
                             category_orders={"source": io.grouped_category_order(df["source"])},
                             title=f"PCoA ({metric}) — all models + real (shared)")
        fig.update_traces(marker=dict(size=5, opacity=0.5))
        if split:
            fig.update_yaxes(matches="y").update_xaxes(matches="x")
            fig.update_layout(height=300 * (len(gens) + 1))   # one row per source
        st.plotly_chart(fig, use_container_width=True)
        nr = len(real_p)
        rr = D[:nr, :nr][np.triu_indices(nr, 1)].mean()
        rows, off = [], nr
        for lab, gp, _ in gens:
            ng = len(gp)
            rows.append({"model": lab, f"{metric} within-real": rr,
                         f"{metric} real↔gen": D[:nr, off:off + ng].mean(),
                         "gap (↓)": abs(D[:nr, off:off + ng].mean() - rr)})
            off += ng
        st.dataframe(pd.DataFrame(rows).set_index("model"), use_container_width=True)
        return

    # ── SEPARATE: one PCoA panel per model ──────────────────────────────────────
    global_real_coords = None
    global_gen_coords: dict[str, np.ndarray] = {}
    if pcoa_basis == "Global root cohort":
        global_real_coords, global_gen_coords = _root_model_basis_coords()
    elif pcoa_basis.startswith("Global"):
        parts = [("real", real_p, None)] + gens
        stack = np.vstack([p for _, p, _ in parts])
        coords_all, _ = diversity.pcoa(_dist(stack, metric))
        off = 0
        global_real_coords = coords_all[off:off + len(real_p)]
        off += len(real_p)
        for lab, gp, _ in gens:
            global_gen_coords[lab] = coords_all[off:off + len(gp)]
            off += len(gp)

    frames, gaps = [], []
    for lab, gen_p, gb in gens:
        m = min(len(real_p), len(gen_p))
        pair_stack = np.vstack([real_p[:m], gen_p[:m]])
        D = _dist(pair_stack, metric)
        if pcoa_basis.startswith("Global"):
            coords = np.vstack([global_real_coords[:m], global_gen_coords[lab][:m]])
        else:
            coords, _ = diversity.pcoa(D)
        kind = ["real"] * m + ["generated"] * m
        if is_batch:
            colour = list(real_lab[:m]) + list(gb[:m])
        elif by_attr:
            colour = list(real_lab[:m]) + ["generated"] * m
        else:
            colour = kind
        frames.append(pd.DataFrame({
            "PCo1": coords[:, 0], "PCo2": coords[:, 1],
            "colour": colour, "kind": kind, "model": lab}))
        rr = D[:m, :m][np.triu_indices(m, 1)].mean()
        rg = D[:m, m:].mean()
        gaps.append(dict(model=lab, **{f"{metric} within-real": rr,
                                       f"{metric} real↔gen": rg,
                                       "gap (↓)": abs(rg - rr)}))

    plot = pd.concat(frames, ignore_index=True)
    if dual_cmap is not None:
        cmap = {**dual_cmap, "generated": "#bbbbbb"}
        colour_order = list(dual_order) + ["generated"]
    elif is_batch:
        cmap = colors.stable_discrete_colors(plot["colour"])
        colour_order = io.grouped_category_order(plot["colour"])
    else:
        cmap = (dict(colors.stable_discrete_colors(plot["colour"]),
                     generated="#bbbbbb") if by_attr
                else {"real": models.REAL_COLOR, "generated": "#d62728"})
        colour_order = io.grouped_category_order(plot["colour"])
    if split:
        # real (top row) vs generated (bottom row) stacked VERTICALLY; one column
        # per model. Two facet rows, so a fixed two-row height reads well.
        fig = px.scatter(plot, x="PCo1", y="PCo2", color="colour",
                         category_orders={"colour": colour_order},
                         facet_row="kind", facet_col="model", color_discrete_map=cmap,
                         height=620,
                         title=f"PCoA ({metric}) — real (top) vs generated (bottom)"
                               + (f" (coloured by {colour_by})" if by_attr else ""))
    else:
        fig = px.scatter(plot, x="PCo1", y="PCo2", color="colour",
                         symbol="kind" if by_attr else None,
                         category_orders={"colour": colour_order},
                         facet_col="model", facet_col_wrap=3, color_discrete_map=cmap,
                         title=f"PCoA ({metric}) — real vs generated"
                               + (f" (coloured by {colour_by})" if by_attr else ""))
    fig.update_traces(marker=dict(size=5, opacity=0.6))
    fig.update_yaxes(matches=None).update_xaxes(matches=None)
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(pd.DataFrame(gaps).set_index("model"), use_container_width=True)


# ── Section: Trees ────────────────────────────────────────────────────────────
def page_trees():
    st.header("Phylogenetic / Taxonomic trees")
    tree_opts = (["cMD — MetaPhlAn3 species (pruned)"] if CMD_ONLY else
                ["cMD — MetaPhlAn3 species (pruned)", "HMC — genus taxonomy"])
    which = st.radio("Tree", tree_opts, horizontal=True)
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
    st.caption(f"{len(taxa)} leaves · "
               f"{sum(1 for n in tree.traverse() if not n.is_leaf())} interior nodes")
    st.plotly_chart(trees.tree_figure(tree, title), use_container_width=True)


# ── Section: Training curves ──────────────────────────────────────────────────
def page_training():
    st.header("Training curves")
    found = runs.find_runs()
    if not found:
        st.info("No training_history.csv found under outputs/.")
        return
    found = sorted(found, key=lambda r: r["mtime"], reverse=True)
    names = [r["name"] for r in found]
    by_name = {r["name"]: r for r in found}
    picked = st.multiselect(
        "Runs", names, default=names[:2],
        format_func=lambda n: (f"{n}  ·  trained "
                                f"{datetime.fromtimestamp(by_name[n]['mtime']):%Y-%m-%d %H:%M}"))
    if not picked:
        return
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
    st.header("Evaluation plots")
    img_dirs = runs.find_image_dirs()
    if not img_dirs:
        st.info("No PNGs found under outputs/. Use **Run control** to generate some.")
        return
    groups = runs.group_eval_dirs(img_dirs)
    glabels = {f"{g}  ·  latest: {groups[g][0]['label']}": g for g in groups}
    gsel = st.selectbox("Eval (grouped by name; shows latest timestamp)",
                        list(glabels), key="eval_group")
    gkey = glabels[gsel]
    versions = groups[gkey]
    vlabels = {f"{v['label']}  ·  {v['folder']}": v for v in versions}
    vsel = st.selectbox("Version (newest first)", list(vlabels), key="eval_version")
    chosen = vlabels[vsel]
    images = chosen["images"]

    flt = st.text_input("Filter by filename / batch (substring)", "")
    if flt:
        images = [p for p in images if flt.lower() in p.lower()]
    st.caption(f"{len(images)} image(s) in {chosen['folder']}/  ·  {chosen['label']}")
    ncol = st.slider("Columns", 1, 4, 2, key="eval_ncol")
    cols = st.columns(ncol)
    for i, p in enumerate(images):
        with cols[i % ncol]:
            st.image(p, caption=p.split("/")[-1], use_container_width=True)

    csvs = runs.find_csvs(str(runs.OUTPUTS_DIR / chosen["folder"]))
    if csvs:
        st.subheader("CSV summaries in this folder")
        csv = st.selectbox("CSV", csvs, key="eval_csv",
                           format_func=lambda p: Path(p).name)
        st.dataframe(pd.read_csv(csv), use_container_width=True)


# ── Section: Run control (launch training / eval reruns) ──────────────────────
def page_runs():
    st.header("Run control")
    st.caption("Launch training or evaluation reruns as background jobs. Output "
               "streams to a logfile; status survives dashboard reruns.")
    tab_train, tab_eval, tab_jobs, tab_models = st.tabs(
        ["Train a model", "Rerun evals", "Jobs", "Models"])
    with tab_train:
        _train_form()
    with tab_eval:
        _eval_form()
    with tab_jobs:
        _jobs_panel()
    with tab_models:
        _models_panel()


def _config_files() -> dict[str, Path]:
    cdir = ROOT / "configs" / "treevae"
    return {p.name: p for p in sorted(cdir.glob("*.json"))}


def _train_form():
    cfgs = _config_files()
    if not cfgs:
        st.info("No base configs found under configs/treevae/.")
        return
    base_name = st.selectbox("Base config", list(cfgs), key="train_base")
    base = json.loads(cfgs[base_name].read_text())
    base = {k: v for k, v in base.items() if not k.startswith("_comment")}
    source = base.get("loader", "cmd")
    cat_cols = io.CMD_CAT_COLS if source == "cmd" else io.HMC_CAT_COLS

    st.markdown("**Covariates** — batch (`b_n`) and label (`s_n`)")
    c1, c2, c3 = st.columns(3)
    batch_col = c1.selectbox(
        "batch_col (b_n)", cat_cols,
        index=cat_cols.index(base.get("batch_col")) if base.get("batch_col")
        in cat_cols else 0, key="train_batchcol")
    UNCOND = "(none — unconditional)"
    label_opts = [UNCOND] + cat_cols
    cur_label = base.get("label_col")
    label_col = c2.selectbox(
        "label_col (s_n)", label_opts,
        index=label_opts.index(cur_label) if cur_label in label_opts else 0,
        key="train_labelcol",
        help="Pick a metadata column to condition s_n on, or "
             "'(none — unconditional)' to switch the disease/target axis off "
             "(u→z module becomes identity → unconditional generation).")
    batch_mode = c3.selectbox("batch_mode", ["fixed", "random_effect"],
                              index=["fixed", "random_effect"].index(
                                  base.get("batch_mode", "fixed")),
                              key="train_batchmode")

    st.markdown("**Model(s) + s_n conditioner**")
    c4, c5, c6 = st.columns(3)
    ALL_MODELS = ["tree", "flat", "dm_tree", "dm_flat", "flat_pln", "taxapln", "taxapln_zi"]
    default_model = base.get("model", "tree")
    models_sel = c4.multiselect(
        "model(s) — select multiple to launch one job each", ALL_MODELS,
        default=[default_model] if default_model in ALL_MODELS else ["tree"],
        key="train_model",
        help="taxapln/taxapln_zi ignore the uz_type/kl_z_weight/zu_prior_scale/"
             "batch_mode fields below (different constructor contract — see "
             "CLAUDE.md's TaxaPLN section); they're harmlessly left unused in "
             "the derived config for those model types.")
    uz_disabled = label_col == UNCOND
    uz_type = c5.selectbox(
        "uz_type (s_n)", ["film", "linear", "mlp", "attention", "xattn1", "mhattn"],
        index=0, key="train_uztype",
        help="Inactive (identity) when label_col is unconditional or single-level.",
        disabled=uz_disabled)
    kl_z_weight = c6.number_input("kl_z_weight", 0.0, 50.0,
                                  float(base.get("kl_z_weight", 1.0)), 0.5,
                                  key="train_klz", disabled=uz_disabled)

    st.markdown("**z/u prior + run length**")
    c7, c8, c9 = st.columns(3)
    zu_prior_scale = c7.number_input("zu_prior_scale", -5.0, 5.0,
                                     float(base.get("zu_prior_scale", 0.0)), 0.5,
                                     key="train_zups", disabled=uz_disabled)
    learn_zu = c7.checkbox("learn_zu_prior_scale",
                           bool(base.get("learn_zu_prior_scale", False)),
                           key="train_learnzu", disabled=uz_disabled)
    epochs = c8.number_input("epochs", 1, 1000, int(base.get("epochs", 300)), 1,
                             key="train_epochs")
    subsample = c9.number_input("subsample (0 = full)", 0, 200000, 0, 500,
                                key="train_subsample",
                                help="Train on a random N-sample subset (smoke test).")
    out_dir_base = st.text_input("out_dir", base.get("out_dir", "outputs/treevae/run"),
                                 key="train_outdir",
                                 help="With multiple models selected, each job's "
                                      "out_dir gets a '_<model>' suffix so they don't "
                                      "collide; with exactly one selected it's used as-is.")

    # build one derived config per selected model (base + shared overrides + that
    # model's own out_dir). batch_col/label_col have no CLI flag on
    # train_treevae.py, so they must travel via the config file. taxapln/taxapln_zi
    # ignore uz_type/kl_z_weight/zu_prior_scale/batch_mode (different constructor
    # contract, see CLAUDE.md) -- harmless extra keys, never read for those types.
    per_model_out_dir = {
        m: (out_dir_base if len(models_sel) == 1 else f"{out_dir_base}_{m}")
        for m in models_sel
    }
    derived_by_model = {}
    for m in models_sel:
        d = dict(base)
        d.update(model=m, batch_mode=batch_mode, batch_col=batch_col,
                 label_col=(None if label_col == UNCOND else label_col),
                 uz_type=uz_type, kl_z_weight=kl_z_weight,
                 zu_prior_scale=zu_prior_scale, learn_zu_prior_scale=learn_zu,
                 epochs=int(epochs), out_dir=per_model_out_dir[m])
        derived_by_model[m] = d
    with st.expander(f"Derived config(s) preview ({len(models_sel)} model(s))"):
        for m, d in derived_by_model.items():
            st.markdown(f"**{m}** → `{per_model_out_dir[m]}`")
            st.json(d)

    launch_label = (f"🚀 Launch training ({len(models_sel)} jobs)" if len(models_sel) > 1
                    else "🚀 Launch training")
    if st.button(launch_label, type="primary", key="train_launch",
                 disabled=not models_sel):
        from datetime import datetime
        launched = []
        for m, d in derived_by_model.items():
            # write the derived run config to the cfgs SUBDIR (kept out of the
            # job-meta glob so list_jobs never mistakes it for a job — see
            # jobs.new_cfg_path). Timestamp includes the model name so parallel
            # launches in the same second never collide on the config filename.
            cfg_path = jobs.new_cfg_path(f"train_cfg_{m}_{datetime.now():%Y%m%d-%H%M%S}")
            cfg_path.write_text(json.dumps(d, indent=2))
            cmd = ["python", "experiments/train_treevae.py",
                   "--config", str(cfg_path), "--device", "cpu"]
            if int(subsample) > 0:
                cmd += ["--subsample", str(int(subsample))]
            jid = jobs.launch(cmd, label=f"train · {per_model_out_dir[m]}")
            launched.append((jid, per_model_out_dir[m]))
        lines = "\n".join(f"- `{jid}` → {od}" for jid, od in launched)
        st.success(f"Launched {len(launched)} job(s). See the **Jobs** tab.\n{lines}")


# the eval-name list mirrors experiments/rerun_evals.py EVALS / DEFAULT_EVALS.
_EVAL_NAMES = ["generation", "evaluation", "sparsity", "disease_real_vs_gen",
               "disease_baseline_c2st", "ibd_eval", "latent_uz", "uz_penalty"]
_EVAL_DEFAULT = ["generation", "disease_real_vs_gen", "disease_baseline_c2st",
                 "ibd_eval", "latent_uz", "uz_penalty"]


def _eval_form():
    # any run dir with a checkpoint (training_history.csv discovery covers them all);
    # sorted most-recent-first (a name can appear in both sources — keep its newest mtime).
    mtimes: dict[str, float] = {}
    for r in runs.find_runs():
        mtimes[r["name"]] = max(mtimes.get(r["name"], 0.0), r["mtime"])
    if models.torch_available():
        for r in models.find_model_runs():
            mtimes[r["name"]] = max(mtimes.get(r["name"], 0.0), r["mtime"])
    run_names = sorted(mtimes, key=lambda n: mtimes[n], reverse=True)
    if not run_names:
        st.info("No runs with a checkpoint found under outputs/.")
        return
    default_idx = run_names.index("treevae/default") \
        if "treevae/default" in run_names else 0
    run_name = st.selectbox("Run to evaluate", run_names, index=default_idx,
                            key="eval_run")
    run_path = f"outputs/{run_name}"

    chosen = st.multiselect("Evals to (re)run — each lands in "
                            "`<name>_<timestamp>/`", _EVAL_NAMES,
                            default=_EVAL_DEFAULT, key="eval_pick")
    c1, c2, c3 = st.columns(3)
    cap = c1.number_input("cap (per cell)", 50, 2500, 300, 50, key="eval_cap")
    top_b = c2.number_input("top batches", 2, 24, 8, 1, key="eval_topb")
    clean = c3.checkbox("Clean old (non-timestamped) folders first", True,
                        key="eval_clean")

    if st.button("🚀 Launch eval rerun", type="primary", key="eval_launch"):
        if not chosen:
            st.warning("Pick at least one eval.")
            return
        cmd = ["python", "experiments/rerun_evals.py", "--run", run_path,
               "--evals", ",".join(chosen), "--cap", str(int(cap)),
               "--top-batches", str(int(top_b)), "--device", "cpu"]
        if clean:
            cmd.append("--clean")
        jid = jobs.launch(cmd, label=f"evals · {run_name}")
        st.success(f"Launched job `{jid}` for {run_name}. See the **Jobs** tab.")


def _jobs_panel():
    cols = st.columns([1, 1, 4])
    if cols[0].button("🔄 Refresh", key="jobs_refresh"):
        st.rerun()
    if cols[1].button("🧹 Clear finished", key="jobs_clear"):
        n = jobs.clear_finished()
        st.toast(f"Cleared {n} finished job(s).")
        st.rerun()

    js = jobs.list_jobs()
    if not js:
        st.info("No jobs launched yet.")
        return
    table = pd.DataFrame([{"job_id": j["job_id"], "label": j["label"],
                           "status": j["status"], "rc": j.get("returncode"),
                           "started": j["started"]} for j in js])
    st.dataframe(table, use_container_width=True, hide_index=True)

    jid = st.selectbox("Inspect job", [j["job_id"] for j in js], key="jobs_sel")
    sel = next(j for j in js if j["job_id"] == jid)
    c1, c2 = st.columns([1, 5])
    if sel["status"] == "running" and c1.button("⏹ Kill", key="jobs_kill"):
        jobs.kill_job(jid)
        st.rerun()
    c2.caption(f"status: **{sel['status']}**" +
               (f" · rc={sel['returncode']}" if sel.get("returncode") is not None
                else ""))
    st.code(jobs.tail_log(jid, 300), language="text")


def _models_panel():
    """Browse trained run dirs (best_model.pt) and delete the ones you don't want.

    Also the place to **rescan** after training: the run list is cached, so models
    trained after the dashboard loaded won't appear in the comparison tabs until
    the cache is cleared here.
    """
    st.caption("Every trained run under `outputs/` (has a best_model.pt). Use "
               "**Rescan** to pick up newly-trained models in the comparison tabs, "
               "or delete runs you no longer need.")
    if st.button("🔄 Rescan checkpoints", key="models_rescan"):
        models.clear_run_caches()
        st.toast("Rescanned — new models now appear in the comparison tabs.")
        st.rerun()

    # torch-free listing (no checkpoint load); enrich with type/source if torch is up.
    rows = models.find_run_dirs()
    if not rows:
        st.info("No trained runs (best_model.pt) found under `outputs/`.")
        return
    meta = {r["path"]: r for r in (models.find_model_runs()
                                   if models.torch_available() else [])}
    table = pd.DataFrame([{
        "run": r["name"],
        "type": models.nice_name(meta[r["path"]]["model_type"]) if r["path"] in meta else "—",
        "source": meta.get(r["path"], {}).get("source", "—"),
        "K": meta.get(r["path"], {}).get("K", "—"),
        "n_batches": meta.get(r["path"], {}).get("n_batches", "—"),
        "batch_col": meta.get(r["path"], {}).get("batch_col", "—"),
        "label_col": meta.get(r["path"], {}).get("label_col", "—"),
        "trained": r["trained_at"], "size (MB)": r["size_mb"],
    } for r in rows])
    st.dataframe(table, use_container_width=True, hide_index=True)

    st.markdown("**Delete runs** — permanently removes the run directory from disk.")
    to_del = st.multiselect("Runs to delete", [r["name"] for r in rows],
                            key="models_del_pick")
    name2path = {r["name"]: r["path"] for r in rows}
    confirm = st.checkbox("Yes, permanently delete the selected run director"
                          "ies (cannot be undone)", key="models_del_confirm")
    if st.button("🗑 Delete selected", type="primary", key="models_del_go",
                 disabled=not (to_del and confirm)):
        ok, errs = [], []
        for name in to_del:
            try:
                models.delete_run(name2path[name]); ok.append(name)
            except Exception as e:  # noqa: BLE001
                errs.append(f"{name}: {e}")
        models.clear_run_caches()
        if ok:
            st.success(f"Deleted {len(ok)} run(s): {', '.join(ok)}")
        for e in errs:
            st.error(e)
        st.rerun()


# ── Router ────────────────────────────────────────────────────────────────────
def _pca2(X, fit=None):
    """2-D PCA. Without ``fit``: fit on X, return (coords, var_frac, fit). With a
    prior ``fit`` (mean, components, frac): project X onto those axes (so real and
    generated share one coordinate frame)."""
    X = np.asarray(X, float)
    if fit is None:
        mu = X.mean(0)
        Xc = X - mu
        _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        comps = Vt[:2]
        frac = ((S ** 2) / (S ** 2).sum())[:2] if S.size else np.zeros(2)
        return Xc @ comps.T, frac, (mu, comps, frac)
    mu, comps, frac = fit
    return (X - mu) @ comps.T, frac, fit


# ── Section: Latent space (u / z) ─────────────────────────────────────────────
def page_latent():
    st.header("Latent space (u / z): real vs generated")
    st.caption(
        "**Estimated** latents = real and generated counts run back through the "
        "encoder. **u** = sample-unaware state latent; **z** = u + the "
        "target(disease) effect. Generated samples are covariate-matched to real "
        "(same batch & disease), so a tight real↔generated overlap means the "
        "generator reproduces the real latent manifold. PCA is fit on the real "
        "latents; generated points are projected onto the same axes. "
        "(Tree / Flat VAE and their DM variants — MB-GAN has no u/z.)")
    cfg = model_comparison_controls("latent")
    if not cfg:
        return
    runs_lat = [(n, m) for n, m in cfg["runs"]
                if models.latent_supported(m["model_type"])]
    if not runs_lat:
        st.info("Pick a **Tree**, **Flat**, or **DM** VAE run — u/z latents "
                "aren't defined for MB-GAN.")
        return

    batch_ids = tuple(b for b, _, _ in
                      models.top_batches(cfg["ref"], cfg["top_n"],
                                         cfg["sort_by"], cfg["batch_min_n"]))
    fkw = model_filter_spec(cfg["ref"], "latent", batch_ids)
    md_all = models.cohort_metadata(cfg["ref"])
    cat_cols = [c for c in (io.CMD_CAT_COLS + io.HMC_CAT_COLS) if c in md_all.columns]

    c1, c2, c3, c4 = st.columns(4)
    gen_mode = c1.radio("Generation", ["vamp", "prior"], horizontal=True,
                        key="latent_mode",
                        help="vamp = seed u by encoding real samples (realistic); "
                             "prior = draw u ~ N(0, I).")
    colour_by = c2.selectbox("Colour by", ["real vs generated", "batch"] + cat_cols,
                             key="latent_colour",
                             help="'batch'/metadata colours BOTH real & generated by "
                                  "their (matched) covariate; symbol marks real vs gen.")
    show = c3.radio("Show", ["both", "real only", "generated only"], horizontal=True,
                    key="latent_show")
    by_attr = colour_by not in ("real vs generated", "batch")
    hue_col = (shade_hue_control(c4, ["batch"] + cat_cols, colour_by,
                                 "latent_shadehue") if by_attr else None)
    separate = st.checkbox(
        "Separate real / generated into stacked panels", key="latent_separate",
        help="Instead of overlaying real (blue) and generated (red) on one "
             "scatter, show them one above the other on the SAME PCA axes — much "
             "easier to see each cloud when they overplot.")

    def _series(md, src, n):
        if colour_by == "real vs generated":
            return np.repeat(src, n)
        col = "batch_label" if colour_by == "batch" else colour_by
        if col in md.columns:
            return md[col].astype("string").fillna("NA").values
        return np.repeat(src, n)

    for name, meta in runs_lat:
        lab = f"{Path(name).name} [{models.nice_name(meta['model_type'])}]"
        st.subheader(lab)
        try:
            u_r, z_r, md_r = (models.latent_real(meta["path"], cfg["ref"], batch_ids,
                                                 cfg["cap"], cfg["seed"], **fkw)
                              if show != "generated only"
                              else (np.zeros((0, 2)), np.zeros((0, 2)), md_all.iloc[[]]))
            u_g, z_g, md_g = (models.latent_gen(meta["path"], cfg["ref"], batch_ids,
                                                cfg["cap"], cfg["seed"], gen_mode, **fkw)
                              if show != "real only"
                              else (np.zeros((0, 2)), np.zeros((0, 2)), md_all.iloc[[]]))
        except Exception as e:  # noqa: BLE001
            st.warning(f"Skipped **{lab}** — {e}")
            continue
        # PCA frame = whichever side is present (prefer real); project the other onto it
        anchor = u_r if len(u_r) >= 3 else u_g
        if len(anchor) < 3:
            st.warning("Too few samples for the current selection.")
            continue

        cmap = ({"real": models.REAL_COLOR, "generated": "#d62728"}
                if colour_by == "real vs generated" else None)
        colour_order = None
        r_lab = _series(md_r, "real", len(md_r))
        g_lab = _series(md_g, "generated", len(md_g))
        if hue_col is not None:
            hue_src = "batch_label" if hue_col == "batch" else hue_col
            rb = (md_r[hue_src].astype("string").fillna("NA").values
                  if len(md_r) and hue_src in md_r.columns else np.array([], dtype=object))
            gb = (md_g[hue_src].astype("string").fillna("NA").values
                  if len(md_g) and hue_src in md_g.columns else np.array([], dtype=object))
            all_lab, cmap, colour_order = colors.batch_shade_colors(
                np.concatenate([rb, gb]), np.concatenate([r_lab, g_lab]))
            r_lab, g_lab = all_lab[:len(rb)], all_lab[len(rb):]
        elif colour_by != "real vs generated":
            cmap = colors.stable_discrete_colors(np.concatenate([r_lab, g_lab]))
        cols = st.columns(2)
        for col, lname, Xr, Xg in [(cols[0], "u", u_r, u_g), (cols[1], "z", z_r, z_g)]:
            fit = None
            frames = []
            if len(Xr):
                cr, frac, fit = _pca2(Xr)
                d = {"PC1": cr[:, 0], "PC2": cr[:, 1], "source": "real",
                     "colour": r_lab}
                frames.append(pd.DataFrame(d))
            if len(Xg):
                cg, frac, fit = _pca2(Xg, fit)   # reuse real's axes if fit set
                d = {"PC1": cg[:, 0], "PC2": cg[:, 1], "source": "generated",
                     "colour": g_lab}
                frames.append(pd.DataFrame(d))
            plot = pd.concat(frames, ignore_index=True)
            scat = dict(x="PC1", y="PC2", color="colour", color_discrete_map=cmap,
                        category_orders={"colour": colour_order
                                         or io.grouped_category_order(plot["colour"])},
                        title=f"{lname}   (PC1 {frac[0]*100:.0f}% · PC2 {frac[1]*100:.0f}%)")
            if separate and plot["source"].nunique() > 1:
                # real (top) vs generated (bottom) on the SAME PCA axes
                fig = px.scatter(plot, facet_row="source", **scat)
                fig.update_yaxes(matches="y").update_xaxes(matches="x")
                fig.update_layout(height=680)
            else:
                fig = px.scatter(
                    plot, symbol="source" if colour_by != "real vs generated" else None,
                    **scat)
            fig.update_traces(marker=dict(size=6, opacity=0.6))
            col.plotly_chart(fig, use_container_width=True)

        # fidelity: real↔gen centroid gap vs within-real spread (per latent)
        if len(u_r) and len(u_g):
            rows = []
            for nm, Xr, Xg in [("u", u_r, u_g), ("z", z_r, z_g)]:
                spread = float(np.linalg.norm(Xr - Xr.mean(0), axis=1).mean())
                gap = float(np.linalg.norm(Xr.mean(0) - Xg.mean(0)))
                rows.append({"latent": nm, "within-real spread": spread,
                             "real↔gen centroid gap": gap,
                             "ratio (↓ better)": gap / max(spread, 1e-9)})
            st.dataframe(pd.DataFrame(rows).set_index("latent"),
                         use_container_width=True)


# ── Section: C2ST (classifier two-sample test) ─────────────────────────────────
def mlp_arch_controls(source: str, key: str) -> dict:
    """MLP-architecture controls for the C2ST tabs, defaulting per data source
    (cMD: K=130 species, ~18.8k samples; HMC: K~61 genera, noisier 16S counts)
    — see :data:`lib.c2st.DEFAULT_ARCH`."""
    d = c2st.default_arch(source)
    with st.expander("MLP classifier architecture", expanded=False):
        c1, c2, c3 = st.columns(3)
        hidden_str = c1.text_input(
            "Hidden layer sizes (comma-sep)",
            ",".join(str(h) for h in d["hidden_layer_sizes"]), key=f"{key}_hidden",
            help="e.g. '64,32' = two hidden layers. Defaults are tuned per "
                 "source — cMD is wider (more taxa & samples); HMC narrower to "
                 "avoid overfitting the noisier genus-level 16S counts.")
        acts = ["relu", "tanh", "logistic"]
        activation = c2.selectbox("Activation", acts,
                                  index=acts.index(d["activation"]),
                                  key=f"{key}_activation")
        alpha = c3.number_input("L2 (alpha)", 0.0, 1.0, float(d["alpha"]),
                                format="%.5f", key=f"{key}_alpha")
        c4, c5, c6 = st.columns(3)
        lr = c4.number_input("Learning rate (init)", 1e-5, 1.0,
                             float(d["learning_rate_init"]), format="%.5f",
                             key=f"{key}_lr")
        max_iter = c5.slider("Max iterations", 50, 1000, int(d["max_iter"]), 50,
                             key=f"{key}_maxiter")
        early_stop = c6.checkbox("Early stopping", value=bool(d["early_stopping"]),
                                 key=f"{key}_earlystop")
    try:
        hidden = tuple(int(x.strip()) for x in hidden_str.split(",") if x.strip())
    except ValueError:
        hidden = None
    if not hidden:
        st.warning("Couldn't parse hidden layer sizes — using the default.")
        hidden = d["hidden_layer_sizes"]
    return dict(hidden_layer_sizes=hidden, activation=activation, alpha=float(alpha),
                learning_rate_init=float(lr), max_iter=int(max_iter),
                early_stopping=bool(early_stop))


def _show_c2st_result(res: dict, label_a: str = "real", label_b: str = "generated"):
    """Render a C2ST result — a binary comparison (``res`` has 'fpr'/'tpr') gets
    the ROC curve; a >2-group comparison gets an out-of-fold confusion matrix
    + per-class one-vs-rest AUC instead (see :func:`lib.c2st.run_c2st_multi`)."""
    is_binary = "fpr" in res
    m1, m2, m3 = st.columns(3)
    m1.metric("Mean AUC (CV)" if is_binary else "Mean macro AUC (CV, one-vs-rest)",
              f"{res['auc_mean']:.3f} ± {res['auc_std']:.3f}")
    m2.metric("Mean accuracy (CV)", f"{res['acc_mean']:.3f} ± {res['acc_std']:.3f}")
    m3.metric("n per group (balanced)", f"{res['n_per_group']:,}")
    if is_binary:
        fig = go.Figure()
        fig.add_scatter(x=res["fpr"], y=res["tpr"], mode="lines",
                        name=f"ROC (AUC={res['overall_auc']:.3f})")
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines",
                        line=dict(dash="dash", color="gray"), showlegend=False)
        fig.update_layout(
            title=f"C2ST ROC — {label_a} vs {label_b} "
                  "(0.5 = indistinguishable, 1.0 = fully separable)",
            xaxis_title="False positive rate", yaxis_title="True positive rate")
        st.plotly_chart(fig, use_container_width=True)
    else:
        classes = res["classes"]
        conf = res["confusion"]
        norm = conf / np.clip(conf.sum(1, keepdims=True), 1, None)
        fig = go.Figure(go.Heatmap(z=norm, x=classes, y=classes, colorscale="Blues",
                                   zmin=0, zmax=1, text=conf, texttemplate="%{text}"))
        fig.update_layout(
            title="Out-of-fold confusion matrix (row-normalised; raw counts shown)",
            xaxis_title="predicted", yaxis_title="actual")
        st.plotly_chart(fig, use_container_width=True)
        pc = pd.DataFrame({"group": list(res["per_class_auc"]),
                           "one-vs-rest AUC": list(res["per_class_auc"].values())})
        st.dataframe(pc.set_index("group"), use_container_width=True)
    st.dataframe(pd.DataFrame({"fold": range(1, len(res["fold_auc"]) + 1),
                               "AUC": res["fold_auc"], "accuracy": res["fold_acc"]}
                              ).set_index("fold"), use_container_width=True)


def _pick_groups(vals: pd.Series, key: str, is_disease: bool
                 ) -> dict[str, np.ndarray]:
    """Pick >=2 groups (disease tokens = one-hot; else exact value match) from
    one multiselect — each picked value becomes its own class. A sample only
    joins a group if it matches EXACTLY ONE of the picked values/tokens (kept
    mutually exclusive even for multi-label disease columns, where a sample
    could otherwise match several picked tokens at once). Returns
    ``{group_label: boolean_mask}``, empty if fewer than 2 groups are picked.

    Also offers two quick-picks so you don't have to hand-pick every value:
    "Select all" (every value becomes its own group) and "Pick top N (by
    count)" (the N largest groups by sample count — e.g. running C2ST across
    the N biggest batches when grouping by batch, without listing them all).
    """
    label = "disease token" if is_disease else "value"
    if is_disease:
        oh = io.multilabel_onehot(vals)
        opts = list(oh.columns)
        counts = oh.sum(0)
    else:
        sv = vals.astype("string").fillna("NA")
        counts = sv.value_counts()
        opts = sorted(counts.index)
    # Both quick-picks must run BEFORE the multiselect below is instantiated —
    # Streamlit raises if session_state for a widget's key is set after that
    # widget already exists in this run.
    sel_key = f"{key}_sel"
    tc1, tc2, tc3 = st.columns([1, 2, 2])
    top_n = tc1.number_input("N", 2, max(2, len(opts)), min(5, len(opts)),
                             key=f"{key}_topn_n", label_visibility="collapsed")
    if tc2.button(f"Top {int(top_n)} (by count)", key=f"{key}_topn_btn",
                 help="Shortcut for grouping by batch: pick the N largest "
                      "groups by sample count (e.g. the N biggest batches) "
                      "instead of hand-picking each one."):
        st.session_state[sel_key] = (
            counts.sort_values(ascending=False).index[: int(top_n)].tolist())
        st.rerun()
    if tc3.button("Select all", key=f"{key}_all",
                 help="Pick every value/token as its own group — turns this "
                      "into an all-groups-at-once multi-class C2ST."):
        st.session_state[sel_key] = opts
        st.rerun()
    sel = st.multiselect(f"Groups ({label}s — pick ≥2)", opts, key=sel_key)

    if len(sel) < 2:
        return {}
    if is_disease:
        raw = {g: oh[g].values for g in sel}
    else:
        sv = vals.astype("string").fillna("NA")
        raw = {g: (sv == g).values for g in sel}
    exclusive = np.vstack([raw[g] for g in sel]).sum(axis=0) == 1
    return {g: (raw[g] & exclusive) for g in sel}


def _fold_progress_cb(bar, prefix: str = "Training"):
    """A ``progress_cb`` for :func:`lib.c2st.run_c2st_multi` that updates an
    already-created ``st.progress`` bar with a fold-by-fold status message —
    so a run of more than a couple of folds isn't a silent multi-second wait."""
    def cb(done: int, total: int) -> None:
        bar.progress(done / total, text=f"{prefix} — fold {done}/{total}…")
    return cb


def _model_loop_progress(bar, i: int, n_models: int, name: str, stage: str):
    """Update ``bar`` for a per-model loop (the C2ST 'Real vs models' tabs
    iterate over every picked model, each running its own multi-fold C2ST) —
    returns a fold-level callback that blends into the SAME bar so the overall
    fraction accounts for both which model and which fold within it."""
    bar.progress(i / n_models, text=f"[{i + 1}/{n_models}] {name} — {stage}")

    def cb(done: int, total: int) -> None:
        bar.progress((i + done / total) / n_models,
                     text=f"[{i + 1}/{n_models}] {name} — fold {done}/{total}…")
    return cb


def _c2st_real():
    source, opts, ds = dataset_controls("c2st")
    props, meta = ds["props"], ds["meta"]
    keep = filter_controls(ds, props, meta, "c2st")
    if not keep.all():
        props, meta = props[keep], meta[keep]
    if len(props) == 0:
        st.warning("No samples for the current filter selection.")
        return

    disease_col = ds.get("disease_col")
    group_cols = list(ds["cat_cols"])
    if ds["batch_col"] not in group_cols:
        group_cols = [ds["batch_col"]] + group_cols
    gcol = st.selectbox("Grouping column (disease / batch / other)", group_cols,
                        key="c2st_gcol")
    groups = _pick_groups(meta[gcol], "c2st_grp", gcol == disease_col)
    if len(groups) < 2:
        st.info(f"Pick ≥2 {gcol} values/tokens to compare.")
        return
    sizes = {g: int(m.sum()) for g, m in groups.items()}
    st.caption(" · ".join(f"**{g}**: {n} samples" for g, n in sizes.items()))
    if any(n < 10 for n in sizes.values()):
        st.warning("Need ≥10 samples in every selected group for a stable C2ST.")
        return

    arch = mlp_arch_controls(source, "c2st_real")
    c1, c2 = st.columns(2)
    n_folds = c1.slider("CV folds", 2, 10, 5, key="c2st_real_folds")
    seed = c2.number_input("Seed", 0, 9999, 0, key="c2st_real_seed")

    if not c2st.available():
        st.error("scikit-learn is required for C2ST — install it to enable this tab.")
        return
    if st.button("Run C2ST", key="c2st_real_run"):
        X = diversity.clr(props.values)
        Xg = {g: X[m] for g, m in groups.items()}
        bar = st.progress(0.0, text="Starting…")
        try:
            res = c2st.run_c2st_multi(Xg, arch, int(seed), int(n_folds),
                                      progress_cb=_fold_progress_cb(bar))
        except Exception as e:  # noqa: BLE001
            bar.empty()
            st.error(f"C2ST failed: {e}")
            return
        bar.empty()
        names = list(groups)
        if len(names) == 2:
            _show_c2st_result(res, names[0], names[1])
        else:
            _show_c2st_result(res)


def _c2st_models():
    st.caption(
        "Generate batch-conditional samples and run the MLP C2ST against real — "
        "classic fidelity check (AUC → 0.5 = the model fools the classifier). Or "
        "test whether a chosen disease/batch/other grouping stays as separable "
        "inside the generated samples as it is in real data ('signal "
        "preservation') — generated samples reuse the matched real sample's "
        "group label position-for-position (same convention as the Latent tab's "
        "'match real disease mix'), not per-sample conditioning.")
    cfg = model_comparison_controls("c2st")
    if not cfg:
        return
    batch_ids = tuple(b for b, _, _ in
                      models.top_batches(cfg["ref"], cfg["top_n"], cfg["sort_by"],
                                         cfg["batch_min_n"]))
    fkw = model_filter_spec(cfg["ref"], "c2st", batch_ids)
    preset_controls(models.run_source(cfg["ref"]), "c2st_models", [
        "c2st_sortby", "c2st_topn", "c2st_top_batch_min_n", "c2st_cap", "c2st_seed",
        "c2st_mfcol", "c2st_mfvals", "c2st_mfdis", "c2st_mf_rich_range",
        "c2st_mf_batch_min_n"], prefixes=("c2st_mf_bf_",))

    source = models.run_source(cfg["ref"])
    arch = mlp_arch_controls(source, "c2st_models")
    n_folds = st.slider("CV folds", 2, 10, 5, key="c2st_models_folds")

    if not c2st.available():
        st.error("scikit-learn is required for C2ST — install it to enable this tab.")
        return

    try:
        real_c, _, _ = models.real_pooled(cfg["ref"], batch_ids, cfg["cap"],
                                          cfg["seed"], **fkw)
        real_meta = models.real_meta_pooled(cfg["ref"], batch_ids, cfg["cap"],
                                            cfg["seed"], **fkw)
    except Exception as e:  # noqa: BLE001
        st.error(f"Sampling real cohort failed: {e}")
        return
    if len(real_c) < 10:
        st.warning("Too few real samples for the current selection.")
        return
    real_X = diversity.clr(models.counts_to_props(real_c))

    test_kind = st.radio("Test", ["Real vs generated (fidelity)",
                                  "Group separation (disease/batch/other)"],
                         key="c2st_models_kind")

    if test_kind.startswith("Real vs"):
        if st.button("Run C2ST for every model", key="c2st_models_run"):
            rows = []
            n_models = len(cfg["runs"])
            bar = st.progress(0.0, text="Starting…")
            for i, (name, meta) in enumerate(cfg["runs"]):
                cb = _model_loop_progress(bar, i, n_models, name, "generating…")
                try:
                    gen_c = models.gen_pooled(meta["path"], cfg["ref"], batch_ids,
                                              cfg["cap"], cfg["seed"], **fkw)
                    gen_X = diversity.clr(models.counts_to_props(gen_c))
                    res = c2st.run_c2st(real_X, gen_X, arch, cfg["seed"],
                                        int(n_folds), progress_cb=cb)
                except Exception as e:  # noqa: BLE001
                    st.warning(f"Skipped **{name}** — {e}")
                    continue
                rows.append(dict(
                    model=f"{name} [{models.nice_name(meta['model_type'])}]",
                    auc=res["auc_mean"], auc_std=res["auc_std"],
                    accuracy=res["acc_mean"], n_per_group=res["n_per_group"]))
            bar.empty()
            if not rows:
                st.warning("No models produced a result.")
                return
            df = pd.DataFrame(rows).set_index("model")
            st.dataframe(df.style.format({"auc": "{:.3f}", "auc_std": "{:.3f}",
                                          "accuracy": "{:.3f}"}),
                        use_container_width=True)
            fig = px.bar(df.reset_index(), x="model", y="auc", error_y="auc_std",
                        title="Real-vs-generated C2ST AUC (→0.5 = indistinguishable)")
            fig.add_hline(y=0.5, line_dash="dash", line_color="gray")
            st.plotly_chart(fig, use_container_width=True)
    else:
        cat_cols = [c for c in (io.CMD_CAT_COLS + io.HMC_CAT_COLS)
                   if c in real_meta.columns]
        group_cols = (["batch_label"] if "batch_label" in real_meta.columns else []) \
            + cat_cols
        if not group_cols:
            st.info("No groupable metadata columns for this cohort.")
            return
        gcol = st.selectbox("Grouping column", group_cols, key="c2st_models_gcol")
        groups = _pick_groups(real_meta[gcol], "c2st_models_grp", gcol == "disease")
        if len(groups) < 2:
            st.info(f"Pick ≥2 {gcol} values/tokens to compare.")
            return
        sizes = {g: int(m.sum()) for g, m in groups.items()}
        st.caption(
            "Real group sizes — " + " · ".join(f"**{g}**: {n}" for g, n in sizes.items())
            + " (generated samples reuse these real positions' groups — matched "
              "batch/disease mix, not per-sample conditioning).")
        if any(n < 10 for n in sizes.values()):
            st.warning("Need ≥10 real samples in every selected group.")
            return

        if st.button("Run group-separation C2ST for every model",
                     key="c2st_models_group_run"):
            Xg_real = {g: real_X[m] for g, m in groups.items()}
            bar = st.progress(0.0, text="Real data…")
            try:
                res_real = c2st.run_c2st_multi(
                    Xg_real, arch, cfg["seed"], int(n_folds),
                    progress_cb=_fold_progress_cb(bar, "Real data"))
            except Exception as e:  # noqa: BLE001
                bar.empty()
                st.error(f"Real C2ST failed: {e}")
                return
            rows = [dict(dataset="real", auc=res_real["auc_mean"],
                        auc_std=res_real["auc_std"],
                        n_per_group=res_real["n_per_group"])]
            n_models = len(cfg["runs"])
            for i, (name, meta) in enumerate(cfg["runs"]):
                cb = _model_loop_progress(bar, i, n_models, name, "generating…")
                try:
                    gen_c = models.gen_pooled(meta["path"], cfg["ref"], batch_ids,
                                              cfg["cap"], cfg["seed"], **fkw)
                    if len(gen_c) != len(real_c):
                        raise ValueError(
                            "generated/real row counts don't match — rerun with "
                            "the same batches/cap/filters.")
                    gen_X = diversity.clr(models.counts_to_props(gen_c))
                    Xg_gen = {g: gen_X[m] for g, m in groups.items()}
                    res_gen = c2st.run_c2st_multi(Xg_gen, arch, cfg["seed"],
                                                  int(n_folds), progress_cb=cb)
                except Exception as e:  # noqa: BLE001
                    st.warning(f"Skipped **{name}** — {e}")
                    continue
                rows.append(dict(
                    dataset=f"{name} [{models.nice_name(meta['model_type'])}]",
                    auc=res_gen["auc_mean"], auc_std=res_gen["auc_std"],
                    n_per_group=res_gen["n_per_group"]))
            bar.empty()
            df = pd.DataFrame(rows).set_index("dataset")
            st.dataframe(df.style.format({"auc": "{:.3f}", "auc_std": "{:.3f}"}),
                        use_container_width=True)
            fig = px.bar(df.reset_index(), x="dataset", y="auc", error_y="auc_std",
                        title=f"Group-separation C2ST AUC by {gcol} "
                              "(real vs each model's generated)")
            fig.add_hline(y=0.5, line_dash="dash", line_color="gray")
            st.plotly_chart(fig, use_container_width=True)


def page_c2st():
    st.header("C2ST (classifier two-sample test)")
    st.caption(
        "Train an MLP to distinguish two OR MORE groups of CLR-transformed "
        "samples — AUC near 0.5 means indistinguishable, near 1.0 means easily "
        "separable (with >2 groups, AUC is the macro one-vs-rest average and "
        "you also get a confusion matrix). Use it either as a real-data "
        "signal-detection probe (can a classifier pick up disease/batch/other "
        "structure?) or as a real-vs-generated fidelity check on trained models.")
    tab_real, tab_models = ((st.container(), None) if MODEL_FREE else
                            st.tabs(["Real data (by group)", "Real vs models"]))
    with tab_real:
        _c2st_real()
    if tab_models is not None:
        with tab_models:
            _c2st_models()


PAGES = {
    "Data EDA": page_eda,
    "Trees": page_trees,
    "Alpha diversity": page_alpha,
    "Beta diversity": page_beta,
    "Latent (u/z)": page_latent,
    "Sparsity": page_sparsity,
    "C2ST": page_c2st,
    "Training curves": page_training,
    "Evaluation plots": page_eval,
    "Run control": page_runs,
}
# these pages exist only to browse/launch trained-model artifacts (checkpoints,
# training curves, eval images, job control) — drop them entirely in public
# mode rather than just hiding the "Real vs models" tabs above.
MODEL_ONLY_PAGES = ("Latent (u/z)", "Training curves", "Evaluation plots",
                    "Run control")
if MODEL_FREE:
    PAGES = {k: v for k, v in PAGES.items() if k not in MODEL_ONLY_PAGES}

st.sidebar.title("cmd_eda")
choice = st.sidebar.radio("Section", list(PAGES))
st.sidebar.caption("Public · cMD + HMC" if MODEL_FREE
                   else "Local dashboard · cMD + HMC")
PAGES[choice]()
