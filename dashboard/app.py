"""TreeRatioVAE EDA + evaluation dashboard.

Local Streamlit app for exploring the two microbiome sources (curatedMetagenomic-
Data + Human Microbiome Compendium), viewing the phylogenetic / taxonomic trees on
disk, importing training curves + (timestamped) evaluation plots, comparing real
data against any trained model on alpha / beta diversity, and launching new
training / evaluation runs from the browser.

Run:  streamlit run dashboard/app.py   (or: ./dashboard/run_dashboard.sh)
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from lib import colors, diversity, filters, io, jobs, models, runs, trees
from lib.paths import ROOT

st.set_page_config(page_title="TreeRatioVAE EDA", layout="wide",
                   initial_sidebar_state="expanded")

SOURCES = {"cMD (curatedMetagenomicData)": "cmd",
           "HMC (Human Microbiome Compendium)": "hmc"}

ALPHA_METRICS = ["richness", "shannon", "simpson", "pielou"]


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


def filter_controls(ds: dict, meta: pd.DataFrame, key: str,
                    expanded: bool = False) -> np.ndarray:
    """Metadata column/value + disease one-hot filter expander -> boolean keep mask.

    Mirrors the filter UI already used on the Beta-diversity page so every plot
    on a page can be restricted to the same subset of samples. ``expanded`` opens
    the expander by default (used on Data EDA so the filters are obviously there).
    """
    disease_col = ds.get("disease_col")
    oh_full = io.multilabel_onehot(meta[disease_col]) if disease_col else None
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
    keep = np.ones(len(meta), dtype=bool)
    if fcol != "(none)" and fvals:
        keep &= meta[fcol].astype("string").fillna("NA").isin(set(fvals)).values
    if sel_dis:
        keep &= oh_full[sel_dis].any(axis=1).values
    return keep


def model_filter_spec(ref: str, key: str, batch_ids=None) -> dict:
    """Filter expander over the cohort metadata for the Real-vs-models tabs.

    Returns a ``{filter_col, filter_vals, filter_dis}`` dict (all hashable) to splat
    into the cached :func:`models.real_pooled` / :func:`models.gen_pooled`, so the
    comparison — and the generation, matched per batch — is restricted to the
    filtered real samples. Same column/value + disease-one-hot UI as
    :func:`filter_controls`, but read from the model cohort's own metadata.

    ``batch_ids`` restricts the value/disease *options* to the batches actually being
    plotted (the top-N), so e.g. the study_name picker only lists included studies.
    """
    md = models.cohort_metadata(ref)
    if batch_ids is not None and "batch_idx" in md.columns:
        md = md[md["batch_idx"].isin({int(b) for b in batch_ids})]
    cat_cols = [c for c in (io.CMD_CAT_COLS + io.HMC_CAT_COLS) if c in md.columns]
    disease_col = "disease" if "disease" in md.columns else None
    oh = io.multilabel_onehot(md[disease_col]) if disease_col else None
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
    return dict(filter_col=fcol, filter_vals=tuple(fvals),
                filter_dis=tuple(sel_dis))


def preset_controls(source: str, key: str, widget_keys: list[str]) -> None:
    """Save / load / delete a named, on-disk filter preset for this page.

    A preset snapshots the current value of every ``widget_keys`` entry in
    ``st.session_state`` (whatever this page's filter + batch-selection widgets
    use) and restores them verbatim on load. Presets are scoped to ``source``
    (cmd/hmc have different filter columns/values, so they don't mix).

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

    keep = filter_controls(ds, meta, "eda", expanded=True)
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
        oh = io.multilabel_onehot(meta[col])
        vc = oh.sum(0).sort_values(ascending=False).head(30)
        title = f"Samples per {col} (one-hot, top 30)"
    else:
        vc = df_for_color(meta, col).value_counts().head(30)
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
            ngrp = cset2.selectbox("Split distribution by",
                                   ["(none)"] + ds["cat_cols"], key="eda_num_grp")

            df = pd.DataFrame({ncol: vals.values})
            if ngrp != "(none)":
                g = df_for_color(meta, ngrp).values
                top = pd.Series(g).value_counts().head(15).index
                df["group"] = [x if x in set(top) else "other" for x in g]
                df = df.dropna(subset=[ncol])
                fig = px.box(df, x="group", y=ncol, points=False,
                             title=f"{ncol} by {ngrp}")
                fig.update_xaxes(categoryorder="median descending")
                if log_x:
                    fig.update_yaxes(type="log")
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
        st.info("Model overlays need **torch** + the `treevae` package and the "
                "`outputs/` checkpoints — install torch to enable them.")
        return None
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

    c0, c1, c2, c3 = st.columns(4)
    sort_lab = c0.selectbox("Sort batches by", sort_opts, key=f"{key}_sortby",
                            help="Rank batches by size or (cMD only) how many "
                                 "non-healthy samples they contain, then take "
                                 "the top N below.")
    top_n = c1.slider("Top batches", 2, 16, 6, key=f"{key}_topn")
    cap = c2.slider("Cap / batch", 50, 600, 300, 50, key=f"{key}_cap")
    seed = c3.number_input("Seed", 0, 9999, 0, key=f"{key}_seed")
    return dict(ref=ref, runs=[(n, name2run[n]) for n in picked],
                top_n=int(top_n), sort_by=io.BATCH_SORTS[sort_lab],
                cap=int(cap), seed=int(seed))


# ── Section: Alpha diversity ──────────────────────────────────────────────────
def page_alpha():
    st.header("Alpha diversity")
    tab_real, tab_models = st.tabs(["Real data (by group)", "Real vs models"])

    with tab_real:
        source, opts, ds = dataset_controls("alpha")
        props, meta = ds["props"], ds["meta"]
        keep = filter_controls(ds, meta, "alpha")
        if not keep.all():
            props, meta = props[keep], meta[keep]
        if len(props) == 0:
            st.warning("No samples for the current filter selection.")
        else:
            alpha = diversity.alpha_diversity(props.values)
            metric = st.selectbox("Metric", ALPHA_METRICS, key="alpha_metric")
            grp = st.selectbox("Group by", ["(none)"] + ds["cat_cols"],
                               key="alpha_grp")
            if grp != "(none)":
                g = df_for_color(meta, grp).values
                top = pd.Series(g).value_counts().head(15).index
                alpha = alpha.copy()
                alpha["group"] = [x if x in set(top) else "other" for x in g]
                fig = px.box(alpha, x="group", y=metric, points=False,
                             title=f"{metric} by {grp}")
                fig.update_xaxes(categoryorder="median descending")
            else:
                fig = px.histogram(alpha, x=metric, nbins=40,
                                   title=f"{metric} distribution")
            st.plotly_chart(fig, use_container_width=True)

    with tab_models:
        st.caption("Generate batch-conditional samples from trained models and "
                   "compare their per-sample alpha diversity to the real cohort.")
        cfg = model_comparison_controls("alpha")
        if not cfg:
            return
        batch_ids = tuple(b for b, _, _ in
                          models.top_batches(cfg["ref"], cfg["top_n"], cfg["sort_by"]))
        fkw = model_filter_spec(cfg["ref"], "alpha", batch_ids)
        preset_controls(models.run_source(cfg["ref"]), "alpha", [
            "alpha_sortby", "alpha_topn", "alpha_cap", "alpha_seed",
            "alpha_mfcol", "alpha_mfvals", "alpha_mfdis"])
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
            fig = make_subplots(rows=1, cols=len(labels), subplot_titles=labels,
                                shared_yaxes=True)
            for i, lab in enumerate(labels, start=1):
                is_real = lab == "real"
                fig.add_trace(go.Histogram(
                    x=series[lab], histnorm="probability density", nbinsx=40,
                    marker_color=models.REAL_COLOR if is_real else None,
                    showlegend=False), row=1, col=i)
            fig.update_layout(title=f"{metric}: real vs generated (separate)")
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
    tab_real, tab_models = st.tabs(["Real data (by group)", "Real vs models"])

    with tab_real:
        source, opts, ds = dataset_controls("sparsity")
        props, meta = ds["props"], ds["meta"]
        keep = filter_controls(ds, meta, "sparsity")
        if not keep.all():
            props, meta = props[keep], meta[keep]
        if len(props) == 0:
            st.warning("No samples for the current filter selection.")
            return

        counts = props.values
        zero_frac = (counts == 0).mean(1)
        richness = (counts > 0).sum(1)
        df = pd.DataFrame({"zero_fraction": zero_frac, "richness": richness})
        grp = st.selectbox("Group by", ["(none)"] + ds["cat_cols"],
                           key="sparsity_grp")
        if grp != "(none)":
            g = df_for_color(meta, grp).values
            top = pd.Series(g).value_counts().head(15).index
            df["group"] = [x if x in set(top) else "other" for x in g]
            fig1 = px.box(df, x="group", y="zero_fraction", points=False,
                         title=f"Per-sample zero fraction by {grp}")
            fig1.update_xaxes(categoryorder="median descending")
            fig2 = px.box(df, x="group", y="richness", points=False,
                         title=f"Per-sample richness by {grp}")
            fig2.update_xaxes(categoryorder="median descending")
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

    with tab_models:
        st.caption("Generate batch-conditional samples and compare zero-structure "
                   "— per-taxon detection rate, per-sample richness, overall "
                   "sparsity — to the real cohort. Toggle the hurdle gate to see "
                   "how much of the fidelity comes from it vs the decoder.")
        cfg = model_comparison_controls("sparsity")
        if not cfg:
            return
        batch_ids = tuple(b for b, _, _ in
                          models.top_batches(cfg["ref"], cfg["top_n"], cfg["sort_by"]))
        fkw = model_filter_spec(cfg["ref"], "sparsity", batch_ids)
        preset_controls(models.run_source(cfg["ref"]), "sparsity", [
            "sparsity_sortby", "sparsity_topn", "sparsity_cap", "sparsity_seed",
            "sparsity_mfcol", "sparsity_mfvals", "sparsity_mfdis"])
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
            fig2 = make_subplots(rows=1, cols=max(len(others), 1),
                                 subplot_titles=others, shared_yaxes=True)
            for i, name in enumerate(others, start=1):
                fig2.add_trace(go.Scatter(
                    y=np.sort(prevs["real"])[::-1], mode="lines", name="real",
                    line=dict(color=models.REAL_COLOR, dash="dash"),
                    showlegend=(i == 1)), row=1, col=i)
                fig2.add_trace(go.Scatter(
                    y=np.sort(prevs[name])[::-1], mode="lines", name=name,
                    showlegend=False), row=1, col=i)
            fig2.update_layout(title="Prevalence spectrum (core → rare) — separate "
                                     "(dashed = real)")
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
            fig3 = make_subplots(rows=1, cols=len(labels), subplot_titles=labels,
                                 shared_yaxes=True)
            for i, name in enumerate(labels, start=1):
                fig3.add_trace(go.Violin(y=richness[name], name=name,
                                         box_visible=True, meanline_visible=True,
                                         showlegend=False), row=1, col=i)
            fig3.update_layout(title="Per-sample richness (#non-zero taxa) — separate")
        st.plotly_chart(fig3, use_container_width=True)


# ── Section: Beta diversity ───────────────────────────────────────────────────
def _dist(props: np.ndarray, name: str) -> np.ndarray:
    return diversity.DISTANCES[name](props)


def page_beta():
    st.header("Beta diversity (PCoA)")
    metric = st.radio("Distance", list(diversity.DISTANCES), horizontal=True,
                      key="beta_metric")
    tab_real, tab_models = st.tabs(["Real ordination (by batch)", "Real vs models"])

    with tab_real:
        _beta_real(metric)
    with tab_models:
        _beta_models(metric)


def _beta_real(metric: str):
    source, opts, ds = dataset_controls("beta")
    props, meta = ds["props"], ds["meta"]
    batch_col = ds["batch_col"]
    disease_col = ds.get("disease_col")
    oh_full = io.multilabel_onehot(meta[disease_col]) if disease_col else None

    preset_controls(source, "beta_real", [
        "beta_batch_sortby", "beta_batch_topn", "beta_batches",
        "beta_filter_col", "beta_filter_vals", "beta_dis"])

    sort_opts = list(io.BATCH_SORTS) if disease_col else ["Batch size"]
    sc1, sc2 = st.columns(2)
    sort_lab = sc1.selectbox("Sort batches by", sort_opts, key="beta_batch_sortby",
                             help="Controls the order of the picker below and its "
                                  "default top-N selection.")
    default_n = sc2.slider("Default top N", 1, 16, 4, key="beta_batch_topn")
    ranked = io.rank_batches(meta, batch_col, disease_col, io.BATCH_SORTS[sort_lab])
    chosen = st.multiselect(f"{batch_col}s (empty = all, capped)",
                            ranked.index.tolist(),
                            default=ranked.index[:default_n].tolist(),
                            key="beta_batches")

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

    color_choices = [batch_col] + ds["cat_cols"]
    if disease_col:
        color_choices += ["disease (one-hot: highlight one)"]
    cb1, cb2 = st.columns([2, 1])
    color_by = cb1.selectbox("Colour by", color_choices, key="beta_color")
    highlight = None
    if color_by.startswith("disease (one-hot"):
        highlight = st.selectbox("Highlight disease", list(oh_full.columns),
                                 key="beta_hl")
    batch_hue = (color_by != batch_col and cb2.checkbox(
        "Shade by batch", value=False, key="beta_batchhue",
        help="Hue = batch, shade = the selected variable's value, so same-batch "
             "points stay one colour family (e.g. shades of red) instead of the "
             "plain discrete palette."))

    cc1, cc2 = st.columns(2)
    mode = cc1.radio("Layout", ["Combined (one ordination)",
                                "Separate (one panel per batch)"], horizontal=True,
                     key="beta_layout")
    cap = cc2.slider("Max samples (O(N²) distance)", 100, 2500, 800, 100,
                     key="beta_real_cap")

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

    if batch_hue:
        legend_col = f"{batch_col} · {color_by}"
        plot_color, cmap, order = colors.batch_shade_colors(
            meta[batch_col].astype(str).values, color)
    else:
        legend_col, plot_color, cmap = color_by, color, None
        order = io.grouped_category_order(color)
    scatter_kwargs = dict(category_orders={legend_col: order})
    if cmap is not None:
        scatter_kwargs["color_discrete_map"] = cmap

    if mode.startswith("Combined"):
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
    batch_ids = tuple(b for b, _, _ in models.top_batches(cfg["ref"], cfg["top_n"], cfg["sort_by"]))
    fkw = model_filter_spec(cfg["ref"], "beta", batch_ids)
    preset_controls(models.run_source(cfg["ref"]), "beta_models", [
        "beta_sortby", "beta_topn", "beta_cap", "beta_seed",
        "beta_mfcol", "beta_mfvals", "beta_mfdis"])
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
    is_batch = colour_by == "batch"
    by_attr = colour_by not in ("real vs generated",)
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
    real_lab = None
    if is_batch or (by_attr and not combined):
        rm = models.real_meta_pooled(cfg["ref"], batch_ids, cfg["cap"], cfg["seed"], **fkw)
        col = "batch_label" if is_batch else colour_by
        real_lab = _cap_cats(rm[col].astype("string").fillna("NA").values[ridx])

    # ── generate per model (subsample, optional batch labels) ───────────────────
    gens = []
    for name, meta in cfg["runs"]:
        lab = f"{name} [{models.nice_name(meta['model_type'])}]"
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
            gb = _cap_cats(models.gen_batch_labels(
                cfg["ref"], batch_ids, cfg["cap"], cfg["seed"], **fkw)[gi])
        gens.append((lab, gen_p[gi], gb))
    if not gens:
        st.warning("No model produced samples for the current selection.")
        return

    # ── COMBINED: one shared ordination, coloured by source (or batch) ──────────
    if combined:
        parts = [("real", real_p, real_lab)] + gens
        stack = np.vstack([p for _, p, _ in parts])
        D = _dist(stack, metric)
        coords, _ = diversity.pcoa(D)
        source = sum(([nm] * len(p) for nm, p, _ in parts), [])
        df = {"PCo1": coords[:, 0], "PCo2": coords[:, 1], "source": source}
        if is_batch:                               # colour by batch, symbol by source
            df["batch"] = np.concatenate([real_lab] + [gb for _, _, gb in gens])
            fig = px.scatter(df, x="PCo1", y="PCo2", color="batch",
                             symbol=None if split else "source",
                             facet_col="source" if split else None,
                             facet_col_wrap=3 if split else None,
                             category_orders={"batch": io.grouped_category_order(df["batch"])},
                             title=f"PCoA ({metric}) — shared ordination, by batch")
        else:
            fig = px.scatter(df, x="PCo1", y="PCo2", color="source",
                             facet_col="source" if split else None,
                             facet_col_wrap=3 if split else None,
                             color_discrete_map={"real": models.REAL_COLOR},
                             category_orders={"source": io.grouped_category_order(df["source"])},
                             title=f"PCoA ({metric}) — all models + real (shared)")
        fig.update_traces(marker=dict(size=5, opacity=0.5))
        if split:
            fig.update_yaxes(matches="y").update_xaxes(matches="x")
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
    frames, gaps = [], []
    for lab, gen_p, gb in gens:
        m = min(len(real_p), len(gen_p))
        stack = np.vstack([real_p[:m], gen_p[:m]])
        D = _dist(stack, metric)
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
    cmap = ({"generated": "#bbbbbb"} if (by_attr and not is_batch)
            else {"real": models.REAL_COLOR, "generated": "#d62728"})
    if split:
        fig = px.scatter(plot, x="PCo1", y="PCo2", color="colour",
                         category_orders={"colour": io.grouped_category_order(plot["colour"])},
                         facet_col="kind", facet_row="model", color_discrete_map=cmap,
                         title=f"PCoA ({metric}) — real vs generated, separate panels"
                               + (f" (coloured by {colour_by})" if by_attr else ""))
    else:
        fig = px.scatter(plot, x="PCo1", y="PCo2", color="colour",
                         symbol="kind" if by_attr else None,
                         category_orders={"colour": io.grouped_category_order(plot["colour"])},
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
    tab_train, tab_eval, tab_jobs = st.tabs(
        ["Train a model", "Rerun evals", "Jobs"])
    with tab_train:
        _train_form()
    with tab_eval:
        _eval_form()
    with tab_jobs:
        _jobs_panel()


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

    st.markdown("**Model + s_n conditioner**")
    c4, c5, c6 = st.columns(3)
    model = c4.selectbox("model", ["tree", "flat", "dm_tree", "dm_flat"],
                         index=["tree", "flat", "dm_tree", "dm_flat"].index(
                             base.get("model", "tree")), key="train_model")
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
    out_dir = st.text_input("out_dir", base.get("out_dir", "outputs/treevae/run"),
                            key="train_outdir")

    # build the derived config (base + overrides). batch_col/label_col have no CLI
    # flag on train_treevae.py, so they must travel via the config file.
    derived = dict(base)
    derived.update(model=model, batch_mode=batch_mode, batch_col=batch_col,
                   label_col=(None if label_col == UNCOND else label_col),
                   uz_type=uz_type, kl_z_weight=kl_z_weight,
                   zu_prior_scale=zu_prior_scale, learn_zu_prior_scale=learn_zu,
                   epochs=int(epochs), out_dir=out_dir)
    with st.expander("Derived config (preview)"):
        st.json(derived)

    if st.button("🚀 Launch training", type="primary", key="train_launch"):
        jobs.JOBS_DIR.mkdir(parents=True, exist_ok=True)
        from datetime import datetime
        cfg_path = jobs.JOBS_DIR / f"train_cfg_{datetime.now():%Y%m%d-%H%M%S}.json"
        cfg_path.write_text(json.dumps(derived, indent=2))
        cmd = ["python", "experiments/train_treevae.py",
               "--config", str(cfg_path), "--device", "cpu"]
        if int(subsample) > 0:
            cmd += ["--subsample", str(int(subsample))]
        jid = jobs.launch(cmd, label=f"train · {out_dir}")
        st.success(f"Launched job `{jid}` → {out_dir}. See the **Jobs** tab.")


# the eval-name list mirrors experiments/rerun_evals.py EVALS / DEFAULT_EVALS.
_EVAL_NAMES = ["generation", "evaluation", "sparsity", "disease_real_vs_gen",
               "disease_baseline_c2st", "ibd_eval", "latent_uz", "uz_penalty"]
_EVAL_DEFAULT = ["generation", "disease_real_vs_gen", "disease_baseline_c2st",
                 "ibd_eval", "latent_uz", "uz_penalty"]


def _eval_form():
    # any run dir with a checkpoint (training_history.csv discovery covers them all).
    run_names = sorted({r["name"] for r in runs.find_runs()}
                       | {r["name"] for r in
                          (models.find_model_runs() if models.torch_available()
                           else [])})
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


# ── Router ────────────────────────────────────────────────────────────────────
PAGES = {
    "Data EDA": page_eda,
    "Trees": page_trees,
    "Alpha diversity": page_alpha,
    "Beta diversity": page_beta,
    "Sparsity": page_sparsity,
    "Training curves": page_training,
    "Evaluation plots": page_eval,
    "Run control": page_runs,
}

st.sidebar.title("TreeRatioVAE EDA")
choice = st.sidebar.radio("Section", list(PAGES))
st.sidebar.caption("Local dashboard · cMD + HMC")
PAGES[choice]()
