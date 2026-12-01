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
import io as pyio
import os
import re
import subprocess
import sys
from importlib import reload
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from lib import (c2st, colors, diversity, filters, history, io, jobs, mmd, models,
                 rdr, runs, scoreboard, trees, workspace)
from lib.paths import ROOT

# Streamlit reruns this script in the same Python process. If this file was
# edited before lib.diversity finished reloading, the process can hold the old
# module object and miss the ordination registry.
if not hasattr(diversity, "ORDINATIONS"):
    diversity = reload(diversity)
if not hasattr(models, "_fresh_treevae_loader") or "ltn_cov" not in models.NICE:
    models = reload(models)

# set by dashboard/run_dashboard_model_free.sh to hide every model-comparison /
# training / checkpoint-management feature, for lab members without trained
# checkpoints under outputs/ — the default (unset) dashboard is unchanged.
MODEL_FREE = os.environ.get("DASHBOARD_MODEL_FREE", "0") == "1"
# set for the public/cloud deployment, where only the small cMD dataset (~19M)
# is committed — hmc_data/ (~739M) stays out of git per .gitignore, so HMC must
# not be offered as a data source there.
CMD_ONLY = os.environ.get("DASHBOARD_CMD_ONLY", "0") == "1"

st.set_page_config(page_title="cmd_eda", layout="wide",
                   initial_sidebar_state="expanded")

# let a Plotly chart wider than its column scroll horizontally (instead of being
# squashed) — used by the "by group" plots that can show every batch (grouped_x).
# Also let long multiselect chips wrap instead of shrinking to unreadable
# ellipses (notably long run paths on the Training curves page).
st.markdown("""
<style>
div[data-testid='stPlotlyChart']{overflow-x:auto;}
.stMultiSelect [data-baseweb='tag']{
  max-width:min(100%, 48rem) !important;
  height:auto !important;
  padding:0.35rem 0.55rem !important;
}
.stMultiSelect [data-baseweb='tag'] span{
  max-width:none !important;
  white-space:normal !important;
  overflow-wrap:anywhere !important;
  text-overflow:clip !important;
  line-height:1.25 !important;
}
</style>
""", unsafe_allow_html=True)

SOURCES = {"cMD (curatedMetagenomicData)": "cmd",
           "HMC (Human Microbiome Compendium)": "hmc"}
if CMD_ONLY:
    # cMD is always offered; HMC only when its data is reachable — in the cloud
    # that means the committed compact EDA artifact (assets/hmc_eda/), since the
    # raw 739M hmc_data/ is gitignored. Locally (raw present) HMC stays offered.
    SOURCES = {k: v for k, v in SOURCES.items()
               if v == "cmd" or io.dataset_available(v)}

ALPHA_METRICS = ["richness", "shannon", "simpson", "pielou", "zero_fraction"]

# Display names for models.GEN_MODES on the shared generation control. The
# stored session_state value stays the bare mode string ("vamp"/"prior"/
# "posterior"), which is what gets passed to models.gen_pooled and saved into
# views -- only the label is decorated.
GEN_MODE_LABELS = {"vamp": "vamp (counterfactual)",
                   "prior": "prior (a priori)",
                   "posterior": "posterior (a posteriori)"}

UPLOAD_SET_COL = "dashboard_sample_set"
UPLOAD_LABEL_COL = "dashboard_upload"
UPLOAD_ID_COL = "uploaded_sample_id"
_SAMPLE_ID_ALIASES = ("sample_id", "sample", "id", "sampleid", "sample_name")
_ABUNDANCE_JSON_KEYS = (
    "taxa", "abundances", "abundance", "props", "proportions", "counts")
_METADATA_JSON_KEYS = ("metadata", "meta")


def restart_streamlit_server() -> None:
    """Spawn a delayed replacement Streamlit process, then exit this one."""
    app_path = Path(__file__).resolve()
    port = st.get_option("server.port")
    address = st.get_option("server.address") or "localhost"
    cmd = [
        sys.executable, "-m", "streamlit", "run", str(app_path),
        "--server.port", str(port),
        "--server.address", str(address),
        "--browser.gatherUsageStats", "false",
    ]
    if st.get_option("server.headless"):
        cmd += ["--server.headless", "true"]
    launcher = (
        "import json, os, subprocess, sys, time\n"
        "cmd = json.loads(sys.argv[1])\n"
        "cwd = sys.argv[2]\n"
        "time.sleep(2.0)\n"
        "subprocess.Popen(cmd, cwd=cwd, env=os.environ.copy(), "
        "start_new_session=True)\n"
    )
    subprocess.Popen(
        [sys.executable, "-c", launcher, json.dumps(cmd), str(ROOT)],
        env=os.environ.copy(),
        cwd=str(ROOT),
        start_new_session=True,
    )
    os._exit(0)

# one-line "what makes this model different" notes for the Run control > Train
# tab's model picker (see CLAUDE.md for the full description of each).
MODEL_NOTES = {
    "tree": "tree-ratio (LTN) VAE: Binomial log-odds cascade "
            "down the MetaPhlAn3 tree, batch entering via the u→z cross-attention "
            "residual; supports a stochastic psi residual and zero-inflation.",
    "flat": "tree-free ablation of `tree` — identical VAE/FiLM/gate machinery, "
            "flat softmax + Multinomial head instead of the tree cascade.",
    "dm_tree": "Beta-Binomial/Dirichlet-Multinomial version of the tree cascade — "
               "conjugate likelihood (closed-form marginal, no extra KL term for "
               "the abundance layer).",
    "dm_flat": "tree-free Dirichlet-Multinomial VAE — a flat Dirichlet draw "
               "replaces DTM's per-tree-node Beta draws.",
    "ltn_cov": "LTN with an explicit diagonal or sparse full node-space "
               "Gaussian residual for covariance ablations.",
    "ln_cov": "tree-free LN counterpart with the same explicit covariance "
              "parameterizations.",
    "mbgan": "MB-GAN baseline — batch-conditional WGAN-GP (no encoder/ELBO). "
             "Trained by train_mbgan.py; uses noise_dim/emb_dim/gp_lambda/n_critic, "
             "ignores the uz/kl_z VAE knobs. Label-agnostic (unconditional).",
}


def default_top_batches(n_batches: int, source: str | None = None,
                        frac: float = 0.10, floor: int = 2,
                        all_below: int = 16) -> int:
    """Default number of batches to show.

    cMD (``source="cmd"``) always defaults to ALL batches — it tops out at a
    few dozen studies (disease_nonnewborn's 64 is the largest cMD cohort),
    cheap enough to show everything, and the per-batch comparison is usually
    the whole point. HMC can run to ~390 batches, where all-at-once is
    genuinely expensive and crashes UMAP, so it keeps the top ``frac`` (10%)
    rule. Cohorts with ``<= all_below`` batches default to ALL of them
    regardless of source (below that, the proportional rule would hide half
    the cohort — combined4's 4 batches → 2 — on exactly the cohorts where
    showing everything is cheap). Raise the slider when you want more.
    """
    import math
    n = max(1, int(n_batches))
    if source == "cmd" or n <= all_below:
        return n
    return int(max(floor, min(n, math.ceil(frac * n))))


def _stratified_subsample(labels, cap: int, seed: int = 0):
    """Positions of ~``cap`` samples spread EVENLY across the distinct labels
    (batches), so a representative slice of *all* batches is kept rather than the
    largest ones dominating. Returns sorted integer positions into ``labels``."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    uniq = np.unique(labels)
    per = max(1, cap // len(uniq))
    out = []
    for u in uniq:
        pos = np.where(labels == u)[0]
        out.append(rng.choice(pos, min(per, len(pos)), replace=False))
    out = np.concatenate(out)
    if len(out) > cap:
        out = rng.choice(out, cap, replace=False)
    return np.sort(out)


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


def show_plot(fig, **kwargs):
    """Render a Plotly figure and expose a per-workspace interactive export."""
    st.plotly_chart(fig, **kwargs)
    workspace.plot_save_button(
        fig, str(st.session_state.get("dashboard_section", "Dashboard")))


def show_box(fig, width):
    """Render a 'by group' figure: explicit wide width + horizontal scroll when
    there are many groups (width set), else fill the container."""
    if width:
        fig.update_layout(width=width)
    show_plot(fig, width=("stretch" if width is None else "content"))


def grouped_box(df: pd.DataFrame, y: str, title: str):
    """Boxplot with per-group sample count in the group label/hover."""
    plot_df = df.copy()
    counts = plot_df["group"].value_counts()
    plot_df["group_n"] = plot_df["group"].map(
        lambda g: f"{g}<br>n={int(counts[g]):,}")
    fig = px.box(plot_df, x="group_n", y=y, points=False, title=title,
                 labels={"group_n": "group", y: y})
    fig.update_traces(
        hovertemplate=f"group=%{{x}}<br>{y}=%{{y}}<extra></extra>")
    return fig


# ── uploaded sample support ───────────────────────────────────────────────────
def _upload_label(label: str | None, fallback: str = "uploaded") -> str:
    label = (label or "").strip()
    return label or fallback


def _upload_slug(label: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", label).strip("_")
    return slug or "uploaded"


def _json_records(obj, metadata_only: bool = False) -> list[dict]:
    """Normalise accepted JSON shapes to row dicts.

    Accepted forms include a list of row objects, {"samples": [...]},
    {"metadata": [...]}, and {"sample_id": {"taxon": value, ...}, ...}. Sample
    rows may keep abundances flat or under one of _ABUNDANCE_JSON_KEYS, with
    metadata under "metadata" / "meta".
    """
    if isinstance(obj, dict):
        if metadata_only and any(k in obj for k in _METADATA_JSON_KEYS):
            for k in _METADATA_JSON_KEYS:
                if k in obj:
                    obj = obj[k]
                    break
        records = (obj.get("samples") or obj.get("rows") or obj.get("data")
                   or obj.get("metadata") or obj.get("meta"))
        taxa_header = obj.get("taxa") if isinstance(obj.get("taxa"), list) else None
        if records is None:
            records = []
            reserved = {"samples", "rows", "data", "taxa", "metadata", "meta"}
            for sid, val in obj.items():
                if sid in reserved:
                    continue
                if isinstance(val, dict):
                    rec = {"sample_id": sid}
                    rec.update(val)
                    records.append(rec)
        if not isinstance(records, list):
            raise ValueError("JSON object must contain a list under samples/rows/data.")
    elif isinstance(obj, list):
        records = obj
        taxa_header = None
    else:
        raise ValueError("JSON upload must be a list or object.")

    rows: list[dict] = []
    for i, item in enumerate(records):
        if not isinstance(item, dict):
            raise ValueError("Every JSON sample/metadata row must be an object.")
        row: dict = {}
        for k in _SAMPLE_ID_ALIASES:
            if k in item:
                row["sample_id"] = item[k]
                break
        if "sample_id" not in row and "sample" in item:
            row["sample_id"] = item["sample"]

        if taxa_header is not None and isinstance(item.get("values"), list):
            for taxon, value in zip(taxa_header, item["values"]):
                row[str(taxon)] = value

        for key, value in item.items():
            key_l = str(key).lower()
            if key_l in _SAMPLE_ID_ALIASES or key == "values":
                continue
            if key in _ABUNDANCE_JSON_KEYS and isinstance(value, dict):
                row.update({str(k): v for k, v in value.items()})
            elif key in _METADATA_JSON_KEYS and isinstance(value, dict):
                row.update({str(k): v for k, v in value.items()})
            elif isinstance(value, dict):
                row.update({f"{key}.{k}": v for k, v in value.items()})
            else:
                row[key] = value
        if "sample_id" not in row:
            row["sample_id"] = f"sample_{i + 1}"
        rows.append(row)
    return rows


def _read_uploaded_table(upload, metadata_only: bool = False) -> pd.DataFrame:
    raw = upload.getvalue()
    suffix = Path(upload.name).suffix.lower()
    if suffix == ".json":
        obj = json.loads(raw.decode("utf-8"))
        df = pd.DataFrame(_json_records(obj, metadata_only=metadata_only))
    elif suffix in (".parquet", ".pq"):
        df = pd.read_parquet(pyio.BytesIO(raw))
    else:
        df = pd.read_csv(pyio.BytesIO(raw), sep=None, engine="python")
    df = df.dropna(axis=1, how="all")
    if df.empty:
        raise ValueError(f"{upload.name} did not contain any rows.")
    return df


def _sample_id_col(df: pd.DataFrame) -> str | None:
    by_lower = {str(c).strip().lower(): c for c in df.columns}
    for alias in _SAMPLE_ID_ALIASES:
        if alias in by_lower:
            return by_lower[alias]
    if len(df.columns):
        first = df.columns[0]
        if str(first).lower().startswith("unnamed") and df[first].notna().any():
            return first
    return None


def _unique_ids(values, label: str) -> list[str]:
    seen: dict[str, int] = {}
    out: list[str] = []
    for i, value in enumerate(values):
        sid = str(value).strip()
        if not sid or sid.lower() in {"nan", "none"}:
            sid = f"{label}_{i + 1}"
        n = seen.get(sid, 0)
        seen[sid] = n + 1
        out.append(sid if n == 0 else f"{sid}.{n + 1}")
    return out


def _taxon_alias_map(taxa: list[str]) -> dict[str, str]:
    buckets: dict[str, set[str]] = {}
    for taxon in taxa:
        aliases = {str(taxon), trees._clean_label(taxon)}
        if ":" in str(taxon):
            aliases.add(str(taxon).split(":", 1)[1])
        for alias in aliases:
            key = re.sub(r"\s+", " ", str(alias).strip())
            if not key:
                continue
            buckets.setdefault(key, set()).add(taxon)
            buckets.setdefault(key.lower(), set()).add(taxon)
    return {k: next(iter(v)) for k, v in buckets.items() if len(v) == 1}


def _taxon_candidates(col: str):
    s = re.sub(r"\s+", " ", str(col).strip())
    yield s
    for prefix in ("taxa.", "abundances.", "abundance.", "counts.",
                   "props.", "proportions."):
        if s.startswith(prefix):
            yield s[len(prefix):]


def _match_taxa_columns(columns, taxa: list[str]) -> dict[str, str]:
    aliases = _taxon_alias_map(taxa)
    matches = {}
    for col in columns:
        for cand in _taxon_candidates(str(col)):
            key = re.sub(r"\s+", " ", cand.strip())
            taxon = aliases.get(key) or aliases.get(key.lower())
            if taxon is not None:
                matches[col] = taxon
                break
    return matches


def _scalarize_metadata(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        out[col] = out[col].map(
            lambda v: json.dumps(v, sort_keys=True)
            if isinstance(v, (dict, list)) else v)
    return out


def _aligned_metadata_upload(upload, sample_ids: list[str],
                             warnings: list[str]) -> pd.DataFrame:
    if upload is None:
        return pd.DataFrame(index=sample_ids)
    md = _read_uploaded_table(upload, metadata_only=True)
    id_col = _sample_id_col(md)
    if id_col is not None:
        ids = md[id_col].astype("string").fillna("").astype(str).str.strip()
        md = md.drop(columns=[id_col])
        md.index = ids
        md = md[~md.index.duplicated(keep="last")]
        missing = len(set(sample_ids) - set(md.index))
        if missing:
            warnings.append(
                f"{missing:,} uploaded sample(s) had no matching metadata row.")
        md = md.reindex(sample_ids)
    elif len(md) == len(sample_ids):
        md.index = sample_ids
    else:
        warnings.append(
            "Metadata file has no sample_id column and its row count does not "
            "match the sample table, so it was ignored.")
        return pd.DataFrame(index=sample_ids)
    return _scalarize_metadata(md)


def _parse_uploaded_samples(sample_upload, metadata_upload, taxa: list[str],
                            label: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    sample_df = _read_uploaded_table(sample_upload)
    id_col = _sample_id_col(sample_df)
    raw_ids = (sample_df[id_col].tolist() if id_col is not None
               else [f"{label}_{i + 1}" for i in range(len(sample_df))])
    sample_ids = _unique_ids(raw_ids, label)
    drop_cols = [id_col] if id_col is not None else []

    candidate_cols = [c for c in sample_df.columns if c not in drop_cols]
    matches = _match_taxa_columns(candidate_cols, taxa)
    if not matches:
        raise ValueError(
            "No uploaded abundance columns matched the active taxa. Use the "
            "template CSV or exact taxon names from the current data source.")

    aligned = pd.DataFrame(0.0, index=sample_ids, columns=taxa)
    for taxon in sorted(set(matches.values())):
        cols = [c for c, t in matches.items() if t == taxon]
        values = sample_df[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        aligned[taxon] = values.sum(axis=1).to_numpy(dtype=float)

    if (aligned < 0).any().any():
        raise ValueError("Uploaded abundances/counts cannot contain negative values.")
    row_sums = aligned.sum(axis=1)
    nonzero = row_sums > 0
    dropped = int((~nonzero).sum())
    if not nonzero.any():
        raise ValueError("Every uploaded sample had a zero total abundance.")
    aligned = aligned.loc[nonzero].div(row_sums.loc[nonzero], axis=0).fillna(0.0)
    sample_ids = [sid for sid, keep in zip(sample_ids, nonzero) if keep]

    meta_cols = [c for c in sample_df.columns if c not in set(drop_cols + list(matches))]
    meta = sample_df.loc[nonzero.to_numpy(), meta_cols].copy()
    meta.index = sample_ids
    meta = _scalarize_metadata(meta)

    warnings: list[str] = []
    attached = _aligned_metadata_upload(metadata_upload, sample_ids, warnings)
    for col in attached.columns:
        meta[col] = attached[col]

    upload_index = [f"upload:{_upload_slug(label)}:{sid}" for sid in sample_ids]
    aligned.index = upload_index
    meta.index = upload_index
    meta[UPLOAD_ID_COL] = sample_ids

    unmatched_numeric = []
    for col in meta_cols:
        s = pd.to_numeric(sample_df[col], errors="coerce")
        if s.notna().any():
            unmatched_numeric.append(str(col))
    stats = dict(
        rows=int(len(aligned)),
        matched_taxa=int(len(set(matches.values()))),
        dropped_zero=dropped,
        unmatched_numeric=unmatched_numeric,
        warnings=warnings,
    )
    return aligned.astype(np.float32), meta, stats


def _extra_cat_cols(meta: pd.DataFrame, base: list[str]) -> list[str]:
    numeric = set(io.numeric_columns(meta))
    base_set = set(base)
    out: list[str] = []
    max_levels = min(250, max(20, len(meta) // 2))
    for col in meta.columns:
        if col in base_set or col in numeric:
            continue
        lc = str(col).lower()
        if col == UPLOAD_ID_COL or lc.endswith("_id") or "accession" in lc:
            continue
        n = meta[col].astype("string").fillna("NA").nunique()
        if 1 < n <= max_levels:
            out.append(col)
    return out


def _with_uploaded_samples(ds: dict, upload_props: pd.DataFrame,
                           upload_meta: pd.DataFrame, label: str) -> dict:
    taxa = list(ds["taxa"])
    base_props = ds["props"][taxa]
    base_meta = ds["meta"].copy()
    base_meta[UPLOAD_SET_COL] = ds.get("name", "reference")
    base_meta[UPLOAD_LABEL_COL] = "(reference)"
    base_meta[UPLOAD_ID_COL] = ""

    # A saved upload may be reopened with a different prevalence/taxa setting.
    # Keep only taxa shared with the active cohort and renormalise rather than
    # failing with a KeyError (or quietly drawing rows that no longer sum to 1).
    add_props = upload_props.reindex(columns=taxa, fill_value=0.0).copy()
    add_sums = add_props.sum(axis=1)
    add_props = add_props.loc[add_sums > 0]
    add_props = add_props.div(add_props.sum(axis=1), axis=0).fillna(0.0)
    add_meta = upload_meta.reindex(add_props.index).copy()
    add_meta[UPLOAD_SET_COL] = f"upload: {label}"
    add_meta[UPLOAD_LABEL_COL] = label
    batch_col = ds["batch_col"]
    if batch_col not in add_meta.columns:
        add_meta[batch_col] = f"upload: {label}"
    else:
        add_meta[batch_col] = add_meta[batch_col].astype("string").fillna(
            f"upload: {label}")
    disease_col = ds.get("disease_col")
    if disease_col and disease_col not in add_meta.columns:
        add_meta[disease_col] = "unknown"

    props = pd.concat([base_props, add_props], axis=0)
    meta = pd.concat([base_meta, add_meta], axis=0, sort=False).reindex(props.index)

    cat_base = [UPLOAD_SET_COL, UPLOAD_LABEL_COL] + list(ds["cat_cols"])
    cat_cols = list(dict.fromkeys([c for c in cat_base if c in meta.columns]))
    cat_cols += _extra_cat_cols(meta, cat_cols)
    num_cols = list(dict.fromkeys((ds.get("num_cols") or []) + io.numeric_columns(meta)))

    out = dict(ds)
    out.update(props=props, meta=meta, cat_cols=cat_cols, num_cols=num_cols,
               taxa=taxa, name=f"{ds.get('name', 'data')} + uploads")
    return out


def sample_upload_controls(source: str, ds: dict) -> tuple[dict, dict | None]:
    """Upload a sample matrix or reopen a saved one, then append it to ``ds``."""
    with st.expander("Uploaded samples", expanded=False):
        st.caption(
            "Compare external samples against the active data source. CSV/"
            "parquet rows are samples and columns are taxa (column-wise); JSON "
            "may use flat rows or a `samples` list with `taxa`/`metadata` "
            "objects. Any non-taxon column is kept as sample metadata.")
        saved = workspace.cohort_picker(source, f"{source}_cohort")
        if saved is not None:
            upload_props, upload_meta, manifest = saved
            matched = len(set(upload_props.columns).intersection(ds["taxa"]))
            if not matched:
                st.warning("This saved cohort has no taxa in common with the current "
                           "source settings. Choose its original taxa/prevalence "
                           "settings or another cohort.")
                return ds, None
            st.success(
                f"Using saved cohort **{manifest['label']}** "
                f"({manifest['rows']:,} sample(s); {matched:,} matching taxa).")
            return (_with_uploaded_samples(ds, upload_props, upload_meta,
                                           manifest["label"]), manifest)
        st.caption("Save an upload below to reuse it in future sessions and saved views.")
        template_cols = ["sample_id"] + list(ds["taxa"]) + ["group", "notes"]
        st.download_button(
            "Download taxa template CSV",
            data=pd.DataFrame(columns=template_cols).to_csv(index=False),
            file_name=f"{source}_upload_template.csv",
            mime="text/csv",
            key=f"{source}_upload_template",
        )
        sample_upload = st.file_uploader(
            "Sample table (CSV, Parquet, or JSON)",
            type=("csv", "parquet", "pq", "json"),
            key=f"{source}_sample_upload")
        metadata_upload = st.file_uploader(
            "Optional metadata table (CSV, Parquet, or JSON)",
            type=("csv", "parquet", "pq", "json"),
            key=f"{source}_sample_metadata_upload",
            help="Attach sample-level metadata by sample_id, or by row order if "
                 "the metadata row count exactly matches the sample table.")
        if sample_upload is None:
            return ds, None
        default_label = Path(sample_upload.name).stem
        label = _upload_label(
            st.text_input("Upload label", value=default_label,
                          key=f"{source}_sample_upload_label"),
            default_label)
        include = st.checkbox("Include uploaded samples in plots", value=True,
                              key=f"{source}_sample_upload_include")
        try:
            upload_props, upload_meta, stats = _parse_uploaded_samples(
                sample_upload, metadata_upload, list(ds["taxa"]), label)
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not load uploaded samples: {e}")
            return ds, None
        st.success(
            f"Loaded {stats['rows']:,} uploaded sample(s); matched "
            f"{stats['matched_taxa']:,}/{len(ds['taxa']):,} active taxa.")
        if stats["dropped_zero"]:
            st.warning(f"Dropped {stats['dropped_zero']:,} zero-total sample(s).")
        if stats["unmatched_numeric"]:
            preview = ", ".join(stats["unmatched_numeric"][:8])
            more = "..." if len(stats["unmatched_numeric"]) > 8 else ""
            st.caption(f"Unmatched numeric columns kept as metadata: {preview}{more}")
        for msg in stats["warnings"]:
            st.warning(msg)
        saved_manifest = None
        save_name = st.text_input("Saved cohort name", value=label,
                                  key=f"{source}_sample_upload_save_name")
        if st.button("Save uploaded cohort", key=f"{source}_sample_upload_save"):
            try:
                saved_manifest = workspace.save_cohort(
                    source, save_name, upload_props, upload_meta)
            except Exception as e:  # noqa: BLE001
                st.error(f"Could not save uploaded cohort: {e}")
            else:
                st.success(
                    f"Saved **{saved_manifest['label']}** to this workspace. "
                    "Choose it above after the next rerun to reuse it.")
        if not include:
            return ds, saved_manifest
        return _with_uploaded_samples(ds, upload_props, upload_meta, label), saved_manifest


# ── shared dataset controls ───────────────────────────────────────────────────
def dataset_controls(key: str) -> tuple[str, dict, dict]:
    """Sidebar/inline controls -> (source, opts, loaded bundle)."""
    labels = list(SOURCES)
    available_labels = [label for label, source in SOURCES.items()
                        if io.dataset_available(source)]
    if not available_labels:
        missing = []
        for label, source in SOURCES.items():
            paths = io.missing_data_files(source)
            if paths:
                missing.append(f"{label}: " + ", ".join(str(p) for p in paths))
        st.error("No dashboard data files found.")
        st.code("\n".join(missing), language="text")
        st.stop()
    label = st.selectbox("Data source", labels, index=0, key=f"src_{key}")
    source = SOURCES[label]
    missing_paths = io.missing_data_files(source)
    if missing_paths:
        st.error(f"{label} data files are not available in this checkout.")
        st.code("\n".join(str(p) for p in missing_paths), language="text")
        st.stop()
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
    ds, saved_cohort = sample_upload_controls(source, ds)
    workspace.set_context(source, opts, saved_cohort)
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

    ``cols`` is the list chosen in the multiselect. The special token
    'real vs generated' means "colour by data source" and 'batch' maps to the
    bundle's ``batch_label`` column; any other entry is a metadata column. When
    only source is selected (or nothing), every row gets ``src`` ('real'/
    'generated'). Multiple metadata columns are composited into one label via
    :func:`multi_group_values`, so a plot can colour by e.g. disease × country at
    once. Missing columns / empty frames degrade to source labels."""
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


def _apply_filter_spec_to_state(spec: dict, keys: dict, meta: pd.DataFrame,
                                cat_cols: list[str], disease_col: str | None,
                                oh_cols: list[str] | None,
                                rich_bounds: tuple[int, int] | None) -> None:
    """Write a ``download_filter_spec``-shaped dict into session_state using the
    widget-key names in ``keys`` (see :func:`upload_filter_spec`), so the next
    rerun's widgets pick it up as their value — the same mechanism
    :func:`preset_controls`'s Load button uses, just translating the friendly
    downloaded field names (``row_filter_col`` etc.) to this page's actual
    ``st.selectbox``/``st.slider`` keys instead of a verbatim state dump.

    Every value is validated against what's actually available in the
    CURRENTLY loaded ``meta``/``cat_cols``/``oh_cols``/``rich_bounds`` before
    being written. A spec saved against a different data source, an older
    "Max samples" subsample, or a differently-filtered cohort can reference a
    column, value, or richness range that no longer exists — and Streamlit's
    selectbox/multiselect/slider raise a ``StreamlitAPIException`` (crashing
    the page) if a pre-seeded session_state value isn't among the widget's
    live ``options``/bounds. This is why upload used to work "sometimes":
    stale/foreign values now get silently dropped or clipped instead."""
    col = spec.get("row_filter_col", "(none)")
    if col not in cat_cols:
        col = "(none)"
    st.session_state[keys["col"]] = col
    vals = list(spec.get("row_filter_vals", []))
    if col != "(none)" and col in meta.columns:
        uniq = set(meta[col].astype("string").fillna("NA").unique())
        vals = [v for v in vals if v in uniq]
    else:
        vals = []
    st.session_state[keys["vals"]] = vals
    dis = list(spec.get("row_filter_diseases", []))
    st.session_state[keys["dis"]] = ([d for d in dis if d in oh_cols]
                                     if oh_cols is not None else [])
    rr = spec.get("richness_range")
    if rr and len(rr) == 2 and rich_bounds:
        rmin, rmax = rich_bounds
        lo = max(int(rr[0]), rmin)
        hi = min(int(rr[1]), rmax)
        if lo <= hi:
            st.session_state[keys["rich"]] = (lo, hi)
    st.session_state[keys["minn"]] = int(spec.get("batch_min_n", 0))
    st.session_state[keys["combine"]] = spec.get("batch_presence_combine", "AND")
    if "ops" in keys:
        # only meaningful where the live cohort actually has subject ids; a spec
        # saved on cMD must not switch on a control HMC never renders.
        has_subj = io.subject_column(meta) is not None
        st.session_state[keys["ops"]] = bool(spec.get("one_per_subject", False)) and has_subj
        st.session_state[keys["ops_seed"]] = int(spec.get("dedup_seed", 0))
    bf = spec.get("batch_presence_filters") or []
    ids = list(range(len(bf))) if bf else [0]
    st.session_state[keys["bf_ids"]] = ids
    st.session_state[keys["bf_counter"]] = len(ids)
    for rid, f in zip(ids, bf):
        fcol = f.get("col", "(none)")
        if fcol not in cat_cols:
            fcol = "(none)"
        fvals = list(f.get("vals", []))
        if fcol == "(none)":
            fvals = []
        elif fcol == disease_col:
            fvals = [v for v in fvals if oh_cols is not None and v in oh_cols]
        elif fcol in meta.columns:
            uniq = set(meta[fcol].astype("string").fillna("NA").unique())
            fvals = [v for v in fvals if v in uniq]
        else:
            fvals = []
        st.session_state[f"{keys['bf_col_prefix']}{rid}"] = fcol
        st.session_state[f"{keys['bf_vals_prefix']}{rid}"] = fvals


def _filter_spec_from_state(keys: dict) -> dict:
    """Normalise this page's filter widget state so presets can load globally."""
    bf = []
    for rid in st.session_state.get(keys["bf_ids"], []):
        col = st.session_state.get(f"{keys['bf_col_prefix']}{rid}", "(none)")
        vals = st.session_state.get(f"{keys['bf_vals_prefix']}{rid}", [])
        if col != "(none)" and vals:
            bf.append({"col": col, "vals": list(vals)})
    rr = st.session_state.get(keys["rich"])
    return {
        "row_filter_col": st.session_state.get(keys["col"], "(none)"),
        "row_filter_vals": list(st.session_state.get(keys["vals"], [])),
        "row_filter_diseases": list(st.session_state.get(keys["dis"], [])),
        "richness_range": [int(rr[0]), int(rr[1])] if rr and len(rr) == 2 else None,
        "batch_presence_filters": bf,
        "batch_presence_combine": st.session_state.get(keys["combine"], "AND"),
        "batch_min_n": int(st.session_state.get(keys["minn"], 0)),
        "one_per_subject": bool(st.session_state.get(keys.get("ops", ""), False)),
        "dedup_seed": int(st.session_state.get(keys.get("ops_seed", ""), 0) or 0),
    }


def _filter_spec_from_legacy_preset(spec: dict) -> dict | None:
    """Extract a normal filter spec from old raw-widget-key presets."""
    if "__filter_spec__" in spec:
        return spec["__filter_spec__"]
    if "row_filter_col" in spec:
        return spec

    col_keys = [k for k in spec if k.endswith("_filter_col") or k.endswith("_mfcol")]
    if not col_keys:
        return None
    col_key = col_keys[0]
    if col_key.endswith("_filter_col"):
        base = col_key.removesuffix("_filter_col")
        vals_key, dis_key, rich_key, minn_key = (
            f"{base}_filter_vals", f"{base}_filter_dis",
            f"{base}_rich_range", f"{base}_batch_min_n")
        bf_ids_key, bf_col_prefix, bf_vals_prefix, combine_key = (
            f"{base}_bf_ids", f"{base}_bf_col_", f"{base}_bf_vals_",
            f"{base}_bf_combine")
    else:
        base = col_key.removesuffix("_mfcol")
        vals_key, dis_key, rich_key, minn_key = (
            f"{base}_mfvals", f"{base}_mfdis",
            f"{base}_mf_rich_range", f"{base}_mf_batch_min_n")
        bf_ids_key, bf_col_prefix, bf_vals_prefix, combine_key = (
            f"{base}_mf_bf_ids", f"{base}_mf_bf_col_", f"{base}_mf_bf_vals_",
            f"{base}_mf_bf_combine")

    bf = []
    for rid in spec.get(bf_ids_key, []):
        col = spec.get(f"{bf_col_prefix}{rid}", "(none)")
        vals = spec.get(f"{bf_vals_prefix}{rid}", [])
        if col != "(none)" and vals:
            bf.append({"col": col, "vals": list(vals)})
    rr = spec.get(rich_key)
    return {
        "row_filter_col": spec.get(col_key, "(none)"),
        "row_filter_vals": list(spec.get(vals_key, [])),
        "row_filter_diseases": list(spec.get(dis_key, [])),
        "richness_range": [int(rr[0]), int(rr[1])] if rr and len(rr) == 2 else None,
        "batch_presence_filters": bf,
        "batch_presence_combine": spec.get(combine_key, "AND"),
        "batch_min_n": int(spec.get(minn_key, 0)),
    }


def upload_filter_spec(upload_key: str, keys: dict, meta: pd.DataFrame,
                       cat_cols: list[str], disease_col: str | None,
                       oh_cols: list[str] | None,
                       rich_bounds: tuple[int, int] | None) -> None:
    """A file-uploader that accepts a JSON downloaded from
    :func:`download_filter_spec` (elsewhere, another page, another session) and
    restores it into THIS page's filter widgets. Must be called before any of
    the widgets named in ``keys`` are instantiated this run (Streamlit only
    honours a pre-set session_state value the run *before* the widget reads
    it), so callers place it at the top of the filters expander and this
    reruns immediately on a new upload rather than falling through to render
    the (stale, about-to-change) widgets this pass.

    ``meta``/``cat_cols``/``disease_col``/``oh_cols``/``rich_bounds`` describe
    what's actually available in the CURRENTLY loaded dataset, so
    :func:`_apply_filter_spec_to_state` can drop/clip values the uploaded spec
    references that no longer exist here (see that function's docstring)."""
    up = st.file_uploader("Upload filter JSON (from a 'Download filter JSON' "
                          "button)", type="json", key=f"{upload_key}_filter_upload")
    if up is None:
        return
    sig_key = f"{upload_key}_filter_upload_sig"
    raw = up.getvalue()
    if st.session_state.get(sig_key) == raw:
        return  # already applied — avoid re-triggering on every rerun
    try:
        spec = json.loads(raw)
    except Exception as e:  # noqa: BLE001
        st.error(f"Could not parse uploaded filter JSON: {e}")
        return
    _apply_filter_spec_to_state(spec, keys, meta, cat_cols, disease_col,
                                oh_cols, rich_bounds)
    st.session_state[sig_key] = raw
    st.success("Filter loaded from upload.")
    st.rerun()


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


def filter_count_summary(meta: pd.DataFrame, keep: np.ndarray, batch_col: str,
                         label: str = "Current filters") -> None:
    """Show retained sample and batch counts for live filter feedback."""
    n = int(np.sum(keep))
    total = len(meta)
    if batch_col in meta.columns and n:
        nb = int(meta.loc[keep, batch_col].nunique())
        bt = int(meta[batch_col].nunique())
        st.caption(f"{label}: {n:,}/{total:,} samples retained "
                   f"({n / max(total, 1):.1%}); {nb:,}/{bt:,} batches.")
    else:
        st.caption(f"{label}: {n:,}/{total:,} samples retained "
                   f"({n / max(total, 1):.1%}).")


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
        # NB: button keys use a "bfbtn_" (not "bf_") prefix deliberately — a
        # button's session_state can't be assigned to (Streamlit raises
        # StreamlitValueAssignmentNotAllowedError), but preset_controls' Save
        # sweeps every "{key}_bf_"-prefixed key into the preset and Load
        # blindly re-assigns all of them; "bf_rm_"/"bf_add" would get swept
        # and then crash the very next Load. "bfbtn_" doesn't match "bf_"
        # (the char after "bf" differs), so it's excluded from that sweep.
        if c3.button("Remove", key=f"{key}_bfbtn_rm_{rid}",
                     disabled=len(st.session_state[ids_key]) <= 1):
            st.session_state[ids_key].remove(rid)
            st.rerun()
    if st.button("+ Add filter", key=f"{key}_bfbtn_add"):
        st.session_state[ids_key].append(st.session_state[counter_key])
        st.session_state[counter_key] += 1
        st.rerun()
    return filters, int(min_n), combine


def one_per_subject_controls(meta: pd.DataFrame, key: str) -> tuple[bool, int]:
    """Checkbox + seed for "keep one random observation per subject".

    Returns (enabled, seed). Renders a disabled note instead of the controls when
    the metadata has no usable subject column (HMC), so the option never looks
    available while silently doing nothing. Widget keys live under ``{key}_ops``
    so :func:`preset_controls` can snapshot them like every other filter.
    """
    if io.subject_column(meta) is None:
        st.caption("One observation per subject — unavailable: this cohort's "
                   "metadata carries no per-sample subject id.")
        return False, 0
    c1, c2 = st.columns([3, 1])
    on = c1.checkbox(
        "One observation per subject (drop repeats at random)",
        key=f"{key}_ops",
        help="Longitudinal studies sample the same participant many times, so "
             "every per-sample statistic (diversity, C2ST, MMD², silhouettes) "
             "over-weights those individuals. This keeps a single seeded-random "
             "observation per (batch, subject), drawn AFTER the filters above so "
             "no subject is lost just because their chosen sample was filtered "
             "out. The viewing analog of the training-time `one_per_subject`.")
    seed = c2.number_input("Dedup seed", min_value=0, max_value=9999, value=0,
                           step=1, key=f"{key}_ops_seed", disabled=not on,
                           help="Which random observation each subject "
                                "contributes; change it to check a conclusion "
                                "isn't an artefact of one draw.")
    return bool(on), int(seed)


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
                    source: str = None, expanded: bool = False) -> np.ndarray:
    """Metadata column/value + disease one-hot + richness filter expander ->
    boolean keep mask.

    Mirrors the filter UI already used on the Beta-diversity page so every plot
    on a page can be restricted to the same subset of samples. ``expanded`` opens
    the expander by default (used on Data so the filters are obviously there).

    Filter state is GLOBAL PER DATA SOURCE, not per page/``key`` — every page
    viewing the same source (cMD or HMC) shares one filter, saved-preset list,
    and upload target, so setting it up once on any page (Data, Alpha,
    Beta, C2ST) applies everywhere else automatically instead of needing
    to be re-entered per page. ``key`` no longer affects the filter widgets
    themselves (kept for API compatibility with existing call sites). Only
    one page renders per script run (``PAGES[choice]()``), so reusing the same
    source-keyed widget ids across pages is safe — no DuplicateWidgetID risk.
    ``source`` ("cmd"/"hmc") enables the on-disk **Saved filters** Save/Load
    panel (no JSON round-trip needed, unlike :func:`upload_filter_spec`); pass
    ``None`` to fall back to the (page-local, non-propagating) ``key``-scoped
    behaviour for a caller with no natural data-source scope.
    """
    gkey = f"filters_{source}" if source else key
    disease_col = ds.get("disease_col")
    oh_full = io.multilabel_onehot(meta[disease_col]) if disease_col else None
    rich = diversity.richness(props.values)
    with st.expander("Filters", expanded=expanded):
        filter_keys = dict(
            col=f"{gkey}_filter_col", vals=f"{gkey}_filter_vals",
            dis=f"{gkey}_filter_dis", rich=f"{gkey}_rich_range",
            minn=f"{gkey}_batch_min_n", combine=f"{gkey}_bf_combine",
            bf_ids=f"{gkey}_bf_ids", bf_counter=f"{gkey}_bf_counter",
            bf_col_prefix=f"{gkey}_bf_col_", bf_vals_prefix=f"{gkey}_bf_vals_",
            ops=f"{gkey}_ops", ops_seed=f"{gkey}_ops_seed")
        oh_cols = list(oh_full.columns) if oh_full is not None else None
        rich_bounds = (int(rich.min()), int(rich.max())) if len(rich) else None
        if source is not None:
            preset_controls(source, gkey, [
                f"{gkey}_filter_col", f"{gkey}_filter_vals", f"{gkey}_filter_dis",
                f"{gkey}_rich_range", f"{gkey}_batch_min_n",
                f"{gkey}_ops", f"{gkey}_ops_seed"],
                prefixes=(f"{gkey}_bf_",), filter_keys=filter_keys,
                meta=meta, cat_cols=ds["cat_cols"], disease_col=disease_col,
                oh_cols=oh_cols, rich_bounds=rich_bounds)
        upload_filter_spec(gkey, filter_keys, meta, ds["cat_cols"], disease_col,
                          oh_cols, rich_bounds)
        fcol = st.selectbox("Filter by metadata column", ["(none)"] + ds["cat_cols"],
                            key=f"{gkey}_filter_col")
        fvals = []
        if fcol != "(none)":
            uniq = sorted(meta[fcol].astype("string").fillna("NA").unique())
            fvals = st.multiselect(f"Keep {fcol} values (empty = all)", uniq,
                                   key=f"{gkey}_filter_vals")
        sel_dis = []
        if disease_col:
            sel_dis = st.multiselect(
                f"Diseases — one-hot OR (col '{disease_col}')", list(oh_full.columns),
                key=f"{gkey}_filter_dis")
        r_lo, r_hi = richness_range_control(rich, gkey)
        one_per_subj, dedup_seed = one_per_subject_controls(meta, gkey)
        st.markdown("**Batch-level presence**")
        presence_filters, min_batch_n, combine = batch_presence_controls(
            meta, ds["batch_col"], ds["cat_cols"], disease_col, gkey)
        download_filter_spec(f"{gkey}_model_free", {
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
            "one_per_subject": bool(one_per_subj),
            "dedup_seed": int(dedup_seed),
        })
    keep = np.ones(len(meta), dtype=bool)
    if fcol != "(none)" and fvals:
        keep &= meta[fcol].astype("string").fillna("NA").isin(set(fvals)).values
    if sel_dis:
        keep &= oh_full[sel_dis].any(axis=1).values
    keep &= (rich >= r_lo) & (rich <= r_hi)
    keep &= batch_level_mask(meta, ds["batch_col"], presence_filters, disease_col,
                             min_batch_n, combine)
    if one_per_subj:
        # drawn LAST, inside the already-filtered cohort (see io.one_per_subject_keep)
        n_before = int(keep.sum())
        keep = io.one_per_subject_keep(meta, keep, batch_col=ds["batch_col"],
                                       seed=dedup_seed)
        st.caption(f"One obs/subject: {n_before:,} → {int(keep.sum()):,} samples "
                   f"(seed {dedup_seed}).")
    filter_count_summary(meta, keep, ds["batch_col"])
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

    Like :func:`filter_controls`, this filter is GLOBAL PER DATA SOURCE (keyed
    off ``models.run_source(ref)``): the Alpha/Beta/Latent/Classifier-test "Real
    vs models" tabs all share one filter (and saved-preset list) per source,
    so it only needs to be set up once. ``key`` is kept for the `download`
    filename only.
    """
    source = models.run_source(ref)
    gkey = f"modelfilters_{source}"
    md = models.cohort_metadata(ref)
    rich = models.cohort_richness(ref)
    if batch_ids is not None and "batch_idx" in md.columns:
        batch_keep = md["batch_idx"].isin({int(b) for b in batch_ids})
        md = md[batch_keep]
        rich = rich[batch_keep.values]
    cat_cols = [c for c in (io.CMD_CAT_COLS + io.HMC_CAT_COLS) if c in md.columns]
    disease_col = "disease" if "disease" in md.columns else None
    oh = io.multilabel_onehot(md[disease_col]) if disease_col else None
    model_batch_col = "batch_label" if "batch_label" in md.columns else "batch_idx"
    assoc = models.batch_phenotype_association(ref)
    if assoc is not None:
        st.caption(
            f"Batch↔disease association in this cohort: Cramér's V = "
            f"{assoc['v']:.2f} ({assoc['level']}, n={assoc['n']:,}). "
            "'Batch reads at chance from u' is only the right expectation "
            "when this is low — where it's moderate/high, some "
            "batch-predictable signal in u is inherited real biology, not "
            "leakage. Read u/z classifier-test AUCs against this, not a "
            "flat chance line.",
            help="Bias-corrected Cramér's V between the batch column and "
                 "`disease` over the whole cohort (not just the current "
                 "filter/batch selection): 0 = independent, 1 = one "
                 "determines the other. Buckets are a rough anchor, not a "
                 "calibrated threshold.")
    with st.expander("Filters (real cohort; generation matches the filtered "
                     "per-batch counts)", expanded=False):
        filter_keys = dict(
            col=f"{gkey}_mfcol", vals=f"{gkey}_mfvals",
            dis=f"{gkey}_mfdis", rich=f"{gkey}_mf_rich_range",
            minn=f"{gkey}_mf_batch_min_n", combine=f"{gkey}_mf_bf_combine",
            bf_ids=f"{gkey}_mf_bf_ids", bf_counter=f"{gkey}_mf_bf_counter",
            bf_col_prefix=f"{gkey}_mf_bf_col_", bf_vals_prefix=f"{gkey}_mf_bf_vals_",
            ops=f"{gkey}_mf_ops", ops_seed=f"{gkey}_mf_ops_seed")
        oh_cols = list(oh.columns) if oh is not None else None
        rich_bounds = (int(rich.min()), int(rich.max())) if len(rich) else None
        preset_controls(source, gkey, [
            f"{gkey}_mfcol", f"{gkey}_mfvals", f"{gkey}_mfdis",
            f"{gkey}_mf_rich_range", f"{gkey}_mf_batch_min_n",
            f"{gkey}_mf_ops", f"{gkey}_mf_ops_seed"],
            prefixes=(f"{gkey}_mf_bf_",), filter_keys=filter_keys,
            meta=md, cat_cols=cat_cols, disease_col=disease_col,
            oh_cols=oh_cols, rich_bounds=rich_bounds)
        upload_filter_spec(f"{gkey}_mf", filter_keys, md, cat_cols, disease_col,
                          oh_cols, rich_bounds)
        fcol = st.selectbox("Filter by metadata column", ["(none)"] + cat_cols,
                            key=f"{gkey}_mfcol")
        fvals = []
        if fcol != "(none)":
            uniq = sorted(md[fcol].astype("string").fillna("NA").unique())
            fvals = st.multiselect(f"Keep {fcol} values (empty = all)", uniq,
                                   key=f"{gkey}_mfvals")
        sel_dis = []
        if disease_col:
            sel_dis = st.multiselect(
                f"Diseases — one-hot OR (col '{disease_col}')", list(oh.columns),
                key=f"{gkey}_mfdis")
        r_lo, r_hi = richness_range_control(rich, f"{gkey}_mf")
        one_per_subj, dedup_seed = one_per_subject_controls(md, f"{gkey}_mf")
        st.markdown("**Batch-level presence**")
        presence_filters, min_batch_n, combine = batch_presence_controls(
            md, model_batch_col, cat_cols, disease_col, f"{gkey}_mf")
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
            "one_per_subject": bool(one_per_subj),
            "dedup_seed": int(dedup_seed),
        }
        download_filter_spec(f"{key}_modeled", spec)
        keep = np.ones(len(md), dtype=bool)
        if fcol != "(none)" and fvals:
            keep &= md[fcol].astype("string").fillna("NA").isin(set(fvals)).values
        if sel_dis:
            keep &= oh[sel_dis].any(axis=1).values
        keep &= (rich >= r_lo) & (rich <= r_hi)
        keep &= batch_level_mask(md, model_batch_col, presence_filters, disease_col,
                                 min_batch_n, combine)
        if one_per_subj:
            n_before = int(keep.sum())
            keep = io.one_per_subject_keep(md, keep, batch_col=model_batch_col,
                                           seed=dedup_seed)
            st.caption(f"One obs/subject: {n_before:,} → {int(keep.sum()):,} real "
                       f"samples (seed {dedup_seed}); the per-batch generated "
                       "count matches the deduplicated real count.")
        filter_count_summary(md, keep, model_batch_col, "Current model filters")
    batch_filters = tuple((f["col"], tuple(f["vals"])) for f in presence_filters)
    return dict(filter_col=fcol, filter_vals=tuple(fvals),
                filter_dis=tuple(sel_dis),
                richness_range=(int(r_lo), int(r_hi)),
                batch_filters=batch_filters, batch_filters_combine=combine,
                batch_min_n=int(min_batch_n),
                one_per_subject=bool(one_per_subj), dedup_seed=int(dedup_seed))


def preset_controls(source: str, key: str, widget_keys: list[str],
                    prefixes: tuple[str, ...] = (),
                    filter_keys: dict | None = None,
                    meta: pd.DataFrame | None = None,
                    cat_cols: list[str] | None = None,
                    disease_col: str | None = None,
                    oh_cols: list[str] | None = None,
                    rich_bounds: tuple[int, int] | None = None) -> None:
    """Save / load / delete a named, on-disk filter preset for this page.

    A preset snapshots the current value of every ``widget_keys`` entry in
    ``st.session_state`` (whatever this page's filter + batch-selection widgets
    use), PLUS every session_state key starting with any of ``prefixes`` — the
    latter covers the batch-presence filter rows added by
    :func:`batch_presence_controls`, whose widget keys (``{key}_bf_*``) are
    dynamic (one per added/removed filter, so they can't be listed statically).
    Restores them on load. Presets are stored under ``source`` (cmd/hmc have
    different filter columns/values, so they don't mix) and shown globally for
    that source across tabs/pages. When ``filter_keys`` is supplied, presets
    are loaded through a normalised filter spec so the same saved filter can
    hydrate any page's Streamlit widget keys. Other preset panels still load
    only keys that are actually ``in widget_keys`` or match ``prefixes``.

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
            spec = filters.load_preset(source, pick)
            if filter_keys is not None:
                fspec = _filter_spec_from_legacy_preset(spec)
                if fspec is not None:
                    _apply_filter_spec_to_state(fspec, filter_keys, meta, cat_cols,
                                                disease_col, oh_cols, rich_bounds)
                    st.rerun()
            else:
                relevant = {k: v for k, v in spec.items()
                           if k in widget_keys or k.startswith(prefixes)}
                if relevant:
                    for k, v in relevant.items():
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
            if filter_keys is not None:
                spec["__filter_spec__"] = _filter_spec_from_state(filter_keys)
            filters.save_preset(source, new_name.strip(), spec)
            n_settings = len(spec) - (1 if "__filter_spec__" in spec else 0)
            st.success(f"Saved **{new_name.strip()}** ({n_settings} settings).")
            st.rerun()


def quant_columns(ds: dict, meta: pd.DataFrame) -> list[str]:
    """Numeric columns for the bundle, recomputed defensively.

    A dataset bundle cached by an *older* Streamlit session may predate the
    ``num_cols`` field; falling back to ``io.numeric_columns(meta)`` means the
    Quantitative-variables panel is never empty when the metadata clearly has
    numeric columns (the stale-cache bug).
    """
    return list(dict.fromkeys((ds.get("num_cols") or []) + io.numeric_columns(meta)))


# ── Section: Data ─────────────────────────────────────────────────────────────
def page_eda():
    st.header("Data")
    source, opts, ds = dataset_controls("eda")
    props, meta = ds["props"], ds["meta"]

    keep = filter_controls(ds, props, meta, "eda", source=source, expanded=True)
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
    with cc1:
        show_plot(px.bar(tax, x="prevalence", y="taxon", orientation="h",
                         title="Prevalence").update_yaxes(autorange="reversed"),
                  width="stretch")
    with cc2:
        show_plot(px.bar(tax, x="mean_abundance", y="taxon", orientation="h",
                         title="Mean relative abundance"
                         ).update_yaxes(autorange="reversed"),
                  width="stretch")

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
                show_plot(fig, width="stretch")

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
                show_plot(fig2, width="stretch")


# ── cohort grouping/picking (shared by every model-comparison page + Training
# curves + Trees) ───────────────────────────────────────────────────────────
def cohort_groups(runs_meta: list[dict]) -> dict[tuple, list[dict]]:
    """Group model-run metadata dicts by (source, cohort_sig) — NOT just
    (source, K) — so only runs trained on the literal same samples/taxa/batches
    land together. K alone is insufficient: two different cohort-building
    recipes can coincidentally land on the same taxa COUNT while having a
    completely different batch encoding underneath (this repo has K=130
    checkpoints with n_batches of 13, 55, 58, and 101). Since a picked cohort's
    reference run's batch indices get reused for every OTHER picked model's own
    generate() call, mixing different-cohort models would silently index into
    the wrong (or out-of-range) batch embedding for those models."""
    by_cohort: dict[tuple, list[dict]] = {}
    for r in runs_meta:
        # .get() guards a stale @st.cache_data result computed by an older
        # find_model_runs() that predates the cohort_sig field — falls back
        # to K-only grouping for just that (rare, self-healing-on-Rescan) case
        # instead of crashing the whole page.
        by_cohort.setdefault((r["source"], r.get("cohort_sig", "")), []).append(r)
    return by_cohort


#: how many runs the "Recently trained" browse mode lists.
RECENT_RUN_LIMIT = 40


def cohort_picker(runs_meta: list[dict], key: str) -> tuple[str, list[dict]] | None:
    """Selectbox over cohorts (grouped runs sharing taxa/batches). Returns
    ``(clabel, cohort_runs)`` for the picked cohort, or None if ``runs_meta``
    is empty.

    Two ways in, because "which cohort was that run in again?" is not answerable
    from memory once a cohort hosts a sweep:

      "Cohort"            group first, then pick models within it.
      "Recently trained"  a FLAT newest-first list of every run, across cohorts.
                          Picking one selects ITS cohort and returns exactly what
                          the cohort mode would have -- so everything downstream
                          (model overlays, bundle reuse) still works on one
                          cohort's runs, which is required: overlaid models must
                          share taxa/batch indices.
    """
    if not runs_meta:
        return None
    by_cohort = cohort_groups(runs_meta)
    cohort_keys = sorted(by_cohort, key=lambda k: (-len(by_cohort[k]), str(k)))

    def _cohort_prefix(run: dict) -> str:
        # The cohort's real name in gen_configs.py's ALL_COHORTS (e.g.
        # "combined10"), when this run's cohort matches one exactly -- falls
        # back to just the source for ad-hoc cohorts with no such entry.
        name = models.cohort_display_name(run)
        return f"{name} ({run['source']})" if name else run["source"]

    clabels = {
        f"{_cohort_prefix(by_cohort[k][0])}  ·  K={by_cohort[k][0]['K']}  ·  "
        f"{by_cohort[k][0]['n_batches']} batches  ({len(by_cohort[k])} runs)"
        f"  —  {models.cohort_tag(by_cohort[k][0])}": k
        for k in cohort_keys
    }
    key_of_clabel = dict(clabels)
    clabel_of_key = {v: k for k, v in clabels.items()}

    browse = st.radio(
        "Browse by", ["Cohort", "Recently trained"], horizontal=True,
        key=f"{key}_browse",
        help="'Recently trained' lists every run newest-first regardless of "
             "cohort — the fastest way back to something you just trained. "
             "Picking one still selects its whole cohort, since models can only "
             "be compared against others sharing the same taxa and batches.")

    if browse == "Recently trained":
        recent = sorted(runs_meta, key=lambda r: -float(r.get("mtime", 0.0)))
        shown = recent[:RECENT_RUN_LIMIT]
        rlabels = {
            f"{r['trained_at']}  ·  {r['name']}"
            f"  [{models.nice_name(r['model_type'])}]"
            f"  —  {models.cohort_tag(r)}": r
            for r in shown
        }
        rlabel = st.selectbox("Run (newest first)", list(rlabels),
                              key=f"{key}_recent")
        picked_run = rlabels[rlabel]
        # Hand the pick to model_comparison_controls so the run you came here
        # for starts out SELECTED rather than needing to be found again in the
        # cohort's model list. Only generatable, current-format runs: the model
        # multiselect filters the others out of its options, and Streamlit raises
        # when session_state holds a value that is not in `options`.
        st.session_state[f"{key}_recent_pick"] = (
            picked_run["name"]
            if models.generation_supported(picked_run["model_type"])
            and not picked_run.get("legacy_incompatible") else None)
        ckey = (picked_run["source"], picked_run.get("cohort_sig", ""))
        # Fall back to the cohort mode if this run's group somehow isn't in the
        # index (a checkpoint predating cohort_sig — cohort_groups() already
        # degrades to K-only grouping for those rather than dropping them).
        if ckey in by_cohort:
            cohort = by_cohort[ckey]
            clabel = clabel_of_key.get(ckey, rlabel)
            if len(shown) < len(recent):
                st.caption(f"Showing the {len(shown)} most recent of "
                           f"{len(recent)} runs.")
            st.caption(f"Cohort of **{picked_run['name']}** — {len(cohort)} run(s) "
                       "share it. " + models.cohort_note(cohort[0]))
            return clabel, cohort

    st.session_state[f"{key}_recent_pick"] = None
    clabel = st.selectbox("Cohort (source · taxa K · batches)", list(clabels),
                          key=f"{key}_cohort",
                          help="The tag after '—' is the short version of the "
                               "note shown below once picked. It describes only "
                               "the shared samples/taxa/batches; each model's "
                               "own s_n covariate is shown in the model picker.")
    cohort = by_cohort[key_of_clabel[clabel]]
    st.caption(models.cohort_note(cohort[0]))
    return clabel, cohort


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

    clabel, cohort = cohort_picker(runs_meta, key)

    # ── experiment-set facet ────────────────────────────────────────────────
    # A cohort that hosts a sweep can carry ~80 runs (combined4: 11 core + 48
    # uz_type + 24 sample_mode), which makes the model picker unusable. The
    # sweeps vary ONE axis each and are tagged in the run name, so faceting on
    # that turns the list back into the handful of runs you actually want to
    # compare. "core" is the 7-model x 2-loss matrix; the sweeps are opt-in.
    def _run_set(name: str) -> str:
        n = name.rsplit("/", 1)[-1]
        if "_arch_" in n:
            return "arch (uz_type sweep)"
        if "_niid_" in n:
            return "niid (sample_mode sweep)"
        if "_ops_" in n:
            return "dedup (one-per-subject)"
        return "core"

    sets_here = sorted({_run_set(r["name"]) for r in cohort},
                       key=lambda s: (s != "core", s))
    if len(sets_here) > 1:
        pick_sets = st.multiselect(
            "Experiment set", sets_here,
            default=["core"] if "core" in sets_here else sets_here[:1],
            key=f"{key}_sets",
            help="Sweeps vary ONE axis and can dominate a cohort's run list. "
                 "'core' is the model x loss_mode matrix; add a sweep only when "
                 "you want to compare along that axis.")
        if pick_sets:
            # Narrowing the facet must not silently evict an already-picked
            # model from the "Models to overlay" selection below -- same
            # "filter narrows the ADD button, not an existing pick" contract
            # as the model-type/loss_mode/etc. filters further down. Without
            # this, deselecting a run's set here drops it out of `cohort` ->
            # `model_options` -> the overlay picker's `options`, and Streamlit
            # silently prunes the now-invalid value from session_state with
            # no error and no warning.
            _already_names = set(st.session_state.get(f"{key}_models", []))
            cohort = [r for r in cohort if _run_set(r["name"]) in pick_sets
                      or r["name"] in _already_names]
        st.caption(f"{len(cohort)} run(s) in the selected set(s).")

    name2run = {r["name"]: r for r in cohort}

    # Switching the Cohort selectbox changes this multiselect's `options`, but
    # Streamlit does NOT prune an already-selected value out of session_state
    # just because it fell out of `options` — so a model picked under a
    # PREVIOUS cohort can silently survive a cohort switch and end up back in
    # `picked` here, mixed in with the new cohort's models. `ref` below is
    # `picked[0]`'s own cohort, so a leftover cross-cohort entry later in the
    # list makes `models._model()` raise a confusing K-mismatch against a
    # `ref` that looks right on screen. Reset the selection whenever the
    # cohort actually changes, so a switch always starts from a clean slate.
    #
    # Identity for "did the cohort change" MUST be the actual (source,
    # cohort_sig) pair, not the displayed `clabel` string: cohort_tag() is
    # explicitly a "short version" summary (models.py docstring), so two
    # genuinely different cohort_sig groups (differing in a
    # _COHORT_SIG_KEYS field the short tag doesn't surface, e.g.
    # row_filter_col or batch_presence_min_n_scope) can render an IDENTICAL
    # clabel — comparing strings would then treat a real cohort switch as a
    # no-op, skip the reset, and let a stale cross-cohort model straight
    # through the multiselect (the exact "shows a model for a different
    # cohort" bug, which can then hang downstream generation on a genuine
    # K-mismatch instead of cleanly erroring).
    cohort_id = (cohort[0].get("source"), cohort[0].get("cohort_sig"))
    last_cohort_key = f"{key}_models_last_cohort"
    if st.session_state.get(last_cohort_key) != cohort_id:
        st.session_state[last_cohort_key] = cohort_id
        st.session_state[f"{key}_models"] = []
        # "Top batches" slider's max below is the NEW cohort's own batch count,
        # which can be smaller than a previously picked cohort's (e.g. 13 vs 58
        # batches) -- a stale session_state value above the new max would make
        # st.slider raise, so drop it and let the slider fall back to its default.
        st.session_state.pop(f"{key}_topn", None)
        # The model-type/loss_mode/uz_type/sample_mode filters below are also
        # cohort-scoped option lists -- a stale pick from the OLD cohort (e.g.
        # a uz_type value that doesn't exist here) wouldn't raise like the
        # slider does, it would just silently filter model_options to empty,
        # which reads as "no models trained" rather than "stale filter".
        for fkey in ("_f_mtype", "_f_loss", "_f_uz", "_f_smode", "_f_gate",
                    "_f_vamp", "_f_freebits", "_f_covreg", "_f_psicov", "_f_psihet"):
            st.session_state.pop(f"{key}{fkey}", None)

    # "Recently trained" browsing exists to get you back to a specific run, so
    # PRE-SELECT it instead of making you find it again in its cohort's list.
    # Keyed on the pick itself, not on cohort_id: choosing a different recent run
    # from the SAME cohort doesn't trip the reset above, and would otherwise
    # leave the previous run selected. Seeding stops the moment the selection is
    # edited by hand for that pick, so it never fights the user.
    recent_pick = st.session_state.get(f"{key}_recent_pick")
    last_seed_key = f"{key}_models_last_seed"
    if recent_pick and st.session_state.get(last_seed_key) != recent_pick:
        st.session_state[last_seed_key] = recent_pick
        st.session_state[f"{key}_models"] = [recent_pick]

    def _lcol_tag(n: str) -> str:
        """The run's MODELLED covariate s_n = batch_col (or 'unconditional').

        NOT label_col: that is a phenotype carried as metadata for colouring and
        scoring, which no model conditions on. This used to print label_col under
        an `s_n=` prefix, a holdover from the design where the phenotype WAS the
        covariate -- it made every run look disease-conditioned when none are.
        """
        r = name2run[n]
        if r.get("unconditional"):
            return "unconditional"
        return r.get("batch_col") or "study_name"

    def _model_pick_order(n: str) -> tuple:
        # pure datetime: newest-trained first (name as a stable tiebreak).
        return (-float(name2run[n].get("mtime", 0.0)), n)

    model_options = sorted(name2run, key=_model_pick_order)
    # Any non-generator model (no generate()/latent) can't be overlaid against
    # real here — hide it from these comparison pages. Nothing in the active
    # model set is non-generator today (DTMM, the one that was, is archived —
    # see models.NON_GENERATOR_MODELS), but the mechanism stays for the future.
    _non_gen = [n for n in model_options
                if not models.generation_supported(name2run[n]["model_type"])]
    model_options = [n for n in model_options
                     if models.generation_supported(name2run[n]["model_type"])]
    if _non_gen:
        st.caption(f"ℹ️ {len(_non_gen)} clustering model(s) hidden here — view them "
                   "in the **Latent → Batch-free space** tab.")

    # pre-rewrite dual-covariate zoo (decoder_type x batch_mode grid) -- loads
    # as a pickle fine but current loader.build_model can't reconstruct it
    # (different state_dict shapes), so every one would fail mid-generation.
    # An all-legacy cohort (e.g. treevae_master_zoo/cmd_healthy_oneper) would
    # otherwise look browsable here and fail one model at a time on "Add".
    _legacy = [n for n in model_options if name2run[n].get("legacy_incompatible")]
    model_options = [n for n in model_options
                     if not name2run[n].get("legacy_incompatible")]
    if _legacy:
        st.caption(f"ℹ️ {len(_legacy)} pre-rewrite checkpoint(s) hidden here — "
                   "the archived decoder_type/batch_mode design can't be "
                   "reconstructed by today's model code.")

    # ── quick-add filters: narrow, preview, bulk-add into the selection ────
    # The picker below always lists every model in this cohort/experiment-set,
    # so a pick from one model type/loss_mode/uz_type combo stays visible (and
    # removable) after these filters move on to another combo. Filtering here
    # only computes a "matches" subset and a one-click "Add" that appends it
    # to the SAME persistent selection -- building a cross-type comparison is
    # then: filter -> Add N -> change filter -> Add N ... instead of hand-
    # picking one model at a time out of a 48-run flat dropdown.
    def _mtype_tag(n: str) -> str:
        return models.nice_name(name2run[n]["model_type"])

    def _gate_tag(n: str) -> str:
        r = name2run[n]
        return r.get("zi_mode", "per_sample") if r.get("zero_inflated") else "none"

    def _free_bits_tag(n: str) -> str:
        fb = name2run[n].get("free_bits", 0.0) or 0.0
        return "off (0.0)" if fb <= 0 else f"{fb:g}"

    def _vamp_tag(n: str) -> str:
        return ("prior + posterior + vamp"
                if models.supports_vamp(name2run[n]["model_type"])
                else "prior only")

    def _psi_cov_tag(n: str) -> str:
        return name2run[n].get("psi_cov") or "-"

    def _psi_hetero_tag(n: str) -> str:
        # only meaningful once a psi_cov is actually set -- a plain LTN/LN/DM/DTM
        # run (psi_cov="-") has no Sigma(z) axis to be on/off, so keep it out of
        # the "global" bucket rather than mislabelling it.
        cov = _psi_cov_tag(n)
        if cov == "-":
            return "-"
        return "Sigma(z) [hetero]" if name2run[n].get("psi_hetero") else "global"

    def _decoder_tag(n: str) -> str:
        # WHERE the per-sample randomness comes from: a decoder that emits a
        # point given z (its dispersion has to come from the gate) vs one that
        # emits distribution parameters and draws vs one with no bottleneck at
        # all. Per-RUN for `tree`, whose psi-residual default flipped on
        # 2026-08-23 -- models.decoder_stochasticity reads it off the
        # checkpoint, so this cannot disagree with the model that gets built.
        return models.decoder_stochasticity(name2run[n])

    _filter_specs = [
        ("Filter: model type", sorted({_mtype_tag(n) for n in model_options}),
         f"{key}_f_mtype", _mtype_tag),
        ("Filter: loss mode",
         sorted({name2run[n].get("loss_mode", "-") for n in model_options}),
         f"{key}_f_loss", lambda n: name2run[n].get("loss_mode", "-")),
        ("Filter: uz_type",
         sorted({name2run[n].get("uz_type", "-") for n in model_options}),
         f"{key}_f_uz", lambda n: name2run[n].get("uz_type", "-")),
        ("Filter: sample_mode",
         sorted({name2run[n].get("sample_mode", "-") for n in model_options}),
         f"{key}_f_smode", lambda n: name2run[n].get("sample_mode", "-")),
        ("Filter: gating", sorted({_gate_tag(n) for n in model_options}),
         f"{key}_f_gate", _gate_tag),
        # "prior only" = no encoder to seed u from a real sample (MB-GAN) --
        # both posterior-conditioned modes, generate(mode="vamp") and the
        # posterior-predictive draw, silently fall back to the same draw as
        # mode="prior". Only shows up (len(opts) > 1 below) once a cohort
        # actually mixes the two.
        ("Filter: generation modes", sorted({_vamp_tag(n) for n in model_options}),
         f"{key}_f_vamp", _vamp_tag),
        # free_bits (CLAUDE.md's "free_bits: the regularizer the GOLD cells
        # never set") only applies to the DM-family conjugate likelihoods
        # (dm_tree) -- it's a no-op key elsewhere, so this filter only
        # shows up (len(opts) > 1 below) once a cohort/set actually has more
        # than one free_bits value on disk to distinguish.
        ("Filter: free_bits", sorted({_free_bits_tag(n) for n in model_options}),
         f"{key}_f_freebits", _free_bits_tag),
        # psi-space covariance ESTIMATION (the sigz sweep): which
        # parameterization, and homoscedastic-global vs per-sample Sigma(z).
        # DECODER STOCHASTICITY -- is the composition a point or a draw given
        # the latent? The axis that separates the conjugate family (Beta/
        # Dirichlet draw) and psi-residual LTN from a plain point decoder,
        # and both from MB-GAN's direct noise-to-composition map.
        ("Filter: decoder", sorted({_decoder_tag(n) for n in model_options}),
         f"{key}_f_decoder", _decoder_tag),
        ("Filter: psi_cov", sorted({_psi_cov_tag(n) for n in model_options}),
         f"{key}_f_psicov", _psi_cov_tag),
        ("Filter: Sigma(z) hetero", sorted({_psi_hetero_tag(n) for n in model_options}),
         f"{key}_f_psihet", _psi_hetero_tag),
    ]
    _active = [(label, opts, fkey, getter)
               for label, opts, fkey, getter in _filter_specs if len(opts) > 1]
    matched = model_options          # no filters active -> everything matches
    if _active:
        cols = st.columns(len(_active))
        for col, (label, opts, fkey, getter) in zip(cols, _active):
            pick = col.multiselect(label, opts, default=[], key=fkey)
            if pick:
                matched = [n for n in matched if getter(n) in pick]
        if len(matched) != len(model_options):
            st.caption(f"{len(matched)} of {len(model_options)} model(s) in this "
                       "cohort/set match the filters above.")

    # Bulk-add row: always available, independent of whether any filter above is
    # active -- with none active `matched` is every model in the cohort/set, so
    # "Add all" here IS the select-all action. `matched` shrinks to whatever the
    # filters narrowed it to when they're used, so the same two controls serve
    # "select everything" and "select everything matching X" without needing two
    # separate UIs.
    already = set(st.session_state.get(f"{key}_models", []))
    new_matches = [n for n in matched if n not in already]
    bcol1, bcol2, bcol3 = st.columns([1.2, 0.8, 1.6])
    if bcol1.button(f"➕ Add all {len(new_matches)}" +
                    (" matching" if len(matched) != len(model_options) else ""),
                    key=f"{key}_add_matched", disabled=not new_matches,
                    help="Append every currently-matched model to the selection "
                         "below, on top of anything already picked."):
        st.session_state[f"{key}_models"] = sorted(
            already | set(new_matches), key=_model_pick_order)
    recent_n = bcol2.number_input("N", min_value=1, max_value=max(1, len(matched)),
                                  value=min(5, max(1, len(matched))), step=1,
                                  key=f"{key}_recent_n", label_visibility="collapsed")
    most_recent = sorted(matched, key=_model_pick_order)[:int(recent_n)]
    new_recent = [n for n in most_recent if n not in already]
    if bcol3.button(f"🕐 Add {len(new_recent)} most recent" +
                    (" matching" if len(matched) != len(model_options) else ""),
                    key=f"{key}_add_recent", disabled=not new_recent,
                    help="Append the N most-recently-trained models (of whatever "
                         "the filters above currently match) to the selection, "
                         "newest first."):
        st.session_state[f"{key}_models"] = sorted(
            already | set(new_recent), key=_model_pick_order)

    # The filters NARROW the picker itself, not just the bulk-add button: picking
    # "DirTree-MN" should leave a scroller containing only DirTree-MN runs. Any
    # ALREADY-SELECTED run stays in `options` regardless of whether it matches --
    # Streamlit raises if session_state holds a value that is not in `options`,
    # and silently dropping someone's selection when they touch a filter would be
    # worse than showing one extra row.
    _already = set(st.session_state.get(f"{key}_models", []))
    picker_options = [n for n in model_options if n in set(matched) or n in _already]

    def _label(n: str) -> str:
        dedup = models.dedup_tag(name2run[n])
        cov_reg = _cov_reg_tag(n)
        return (f"{n}  [{models.nice_name(name2run[n]['model_type'])}]"
                f"  ·  s_n={_lcol_tag(n)}"
                f"  ·  {name2run[n].get('loss_mode', '-')}"
                + (f"  ·  {cov_reg}" if cov_reg != "none" else "")
                + (f"  ·  ⚠️ {dedup}" if dedup else "")
                + f"  ·  trained {name2run[n]['trained_at']}")

    picked = st.multiselect(
        "Models to overlay vs real", picker_options,
        default=[], key=f"{key}_models", format_func=_label)
    # belt-and-suspenders: never let a stale cross-cohort entry — a non-generator
    # (DTMM), or a legacy pre-rewrite checkpoint left in session_state from
    # before it was filtered — reach `ref` below.
    picked = [p for p in picked if p in name2run
              and models.generation_supported(name2run[p]["model_type"])
              and not name2run[p].get("legacy_incompatible")]
    if not picked:
        st.caption("Select ≥1 model to generate samples and overlay against real "
                   "(generation runs on demand; the first build of the cohort "
                   "bundle takes ~30 s, then it's cached).")
        return None

    ref = name2run[picked[0]]["path"]   # reference cohort = first picked model
    ref_source = models.run_source(ref)
    sort_opts = models.batch_sort_options(ref)

    c0, c1, c2, c3, c4 = st.columns(5)
    sort_lab = c0.selectbox("Sort batches by", sort_opts, key=f"{key}_sortby",
                            help="Rank batches by size or (cMD only) how many "
                                 "non-healthy samples they contain, then take "
                                 "the top N below.")
    n_batches = int(cohort[0].get("n_batches", -1))
    top_n_max = n_batches if n_batches > 0 else 16
    if top_n_max <= 2:
        c1.caption(f"Top batches: {top_n_max} (only {top_n_max} in this cohort)")
        top_n = top_n_max
    else:
        top_n = c1.slider("Top batches", 2, top_n_max,
                          default_top_batches(top_n_max, ref_source),
                          key=f"{key}_topn",
                          help="cMD always defaults to ALL batches (disease_nonnewborn's "
                               "64 is the largest cMD cohort — still cheap). HMC defaults "
                               "to the top 10% above 16 batches (~390 → 39) because "
                               "all-at-once is slow/crashes UMAP there. Raise or lower "
                               "freely.")
    min_batch_n = c2.number_input("Min batch n", min_value=0, value=0, step=1,
                                  key=f"{key}_top_batch_min_n",
                                  help="Only choose top batches with at least this "
                                       "many cohort samples. 0 disables this.")
    cap = c3.slider("Cap / batch", 50, 600, 300, 50, key=f"{key}_cap")
    seed = c4.number_input("Seed", 0, 9999, 0, key=f"{key}_seed")
    # PER-PAGE generation mode: keyed on `key`, so Alpha/Beta/Latent/Classifier
    # test/MMD²/RDR each carry their own independent choice rather than one
    # dashboard-wide setting -- e.g. leave RDR on the realistic "vamp" seeding
    # while checking a page's ambient-diversity behaviour under "prior".
    g1, g2 = st.columns([3, 1])
    gen_mode = g1.radio(
        "Generation", list(models.GEN_MODES), horizontal=True,
        key=f"{key}_genmode", format_func=GEN_MODE_LABELS.get,
        help="Where the latent that gets decoded comes from. "
             "**prior** (a priori) = u ~ N(0, I), no real sample involved — the "
             "model's own ambient distribution. **posterior** (a posteriori) = "
             "encode each matched real sample and draw fresh u ~ q(u|x,s), "
             "decoded under that sample's OWN batch — a posterior-predictive "
             "replicate of the real cohort, paired row-for-row with it. "
             "**vamp** = encode a RANDOM real sample and decode it at the "
             "TARGET batch (counterfactual transfer; posterior-seeded but "
             "unpaired). Applies to every generated-sample plot on this page.")
    # DRAWS PER REAL SAMPLE. Under "posterior" this is literally n_rep of the
    # posterior-predictive replicate; under "prior"/"vamp" the draws are
    # unpaired, so it just multiplies the size of the generated cloud by the
    # same factor. Either way the generated array comes back replicate-major
    # (n_draws stacked copies of the real ordering), so per-real-row labels and
    # masks still line up after a tile -- see models._stack_reps.
    n_draws = int(g2.number_input(
        "Draws / real sample", min_value=1, max_value=20, value=1, step=1,
        key=f"{key}_ndraws",
        help="How many generated samples each matched real sample is worth. "
             "1 (default) keeps the generated cohort the same size as the real "
             "one — what every documented number on this project was measured "
             "at. >1 shrinks the Monte-Carlo noise of a generated summary at "
             "linear cost, and under **posterior** gives each real sample its "
             "own set of replicates."))
    no_enc = sorted({models.nice_name(name2run[n]["model_type"]) for n in picked
                     if not models.supports_vamp(name2run[n]["model_type"])})
    if no_enc and gen_mode in ("vamp", "posterior"):
        st.caption(
            f"⚠️ {', '.join(no_enc)} has no encoder to seed u from a real "
            f"sample — under **{gen_mode}** it silently falls back to the same "
            "draw as **prior**. Use the 'Filter: generation modes' picker above "
            "to separate these out.")
    if gen_mode == "posterior":
        st.caption(
            "**posterior** conditions on the real samples themselves, so it "
            "measures how well the model reconstructs a cohort it was given, "
            "not how well it generates one from scratch — read it alongside "
            "**prior**, not instead of it.")
    selected_batches = models.top_batches(ref, int(top_n), io.BATCH_SORTS[sort_lab],
                                          int(min_batch_n))
    raw_n = sum(n for _, _, n in selected_batches)
    capped_n = sum(min(n, int(cap)) for _, _, n in selected_batches)
    st.caption(
        f"Selected batches before extra filters: {raw_n:,} real samples across "
        f"{len(selected_batches):,} batches; up to {capped_n:,} real samples after "
        f"the {int(cap):,}/batch cap, plus up to {capped_n * n_draws:,} generated "
        f"samples per selected model"
        + (f" ({n_draws} draws x {capped_n:,})" if n_draws > 1 else "")
        + ". Filters below can reduce this further.")
    # display/compare selected models in datetime order (newest first) rather than
    # the multiselect's click order, so every panel is consistently time-sorted.
    picked = sorted(picked, key=lambda n: -float(name2run[n].get("mtime", 0.0)))
    return dict(ref=ref, runs=[(n, name2run[n]) for n in picked],
                top_n=int(top_n), sort_by=io.BATCH_SORTS[sort_lab],
                batch_min_n=int(min_batch_n), cap=int(cap), seed=int(seed),
                gen_mode=gen_mode, n_draws=int(n_draws))


# ── Section: Alpha diversity ──────────────────────────────────────────────────
def page_alpha():
    st.header("Alpha diversity")
    tab_real, tab_models, tab_ppc = (
        (st.container(), None, None) if MODEL_FREE else
        st.tabs(["Real data (by group)", "Real vs models",
                "Posterior predictive check"]))

    with tab_real:
        source, opts, ds = dataset_controls("alpha")
        props, meta = ds["props"], ds["meta"]
        keep = filter_controls(ds, props, meta, "alpha", source=source)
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
                show_plot(fig, width="stretch")

    if tab_models is not None:
        with tab_models:
            _alpha_models()
    if tab_ppc is not None:
        with tab_ppc:
            _alpha_ppc()


def _ppc_scatter(observed: np.ndarray, lo: np.ndarray, hi: np.ndarray,
                 title: str, xlabel: str) -> go.Figure:
    """Observed-vs-posterior-predictive-interval scatter: a diagonal
    reference line plus a vertical 95% interval per point, sorted by the
    observed value along x (the classic Bayesian PPC layout)."""
    order = np.argsort(observed)
    x, lo_s, hi_s = observed[order], lo[order], hi[order]
    mid = (lo_s + hi_s) / 2
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                             line=dict(color="lightgray", dash="dash"),
                             showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=x, y=mid, mode="markers",
        error_y=dict(type="data", symmetric=False,
                     array=hi_s - mid, arrayminus=mid - lo_s,
                     thickness=1, width=0),
        marker=dict(size=4, color=models.REAL_COLOR),
        showlegend=False,
        hovertemplate=f"{xlabel}=%{{x:.3f}}<br>95%% PPI=[%{{customdata[0]:.3f}}, "
                      "%{customdata[1]:.3f}]<extra></extra>",
        customdata=np.stack([lo_s, hi_s], axis=1)))
    fig.update_layout(title=title, xaxis_title=f"observed {xlabel}",
                      yaxis_title="posterior predictive interval (95%)",
                      xaxis=dict(range=[0, 1]), yaxis=dict(range=[0, 1]))
    return fig


def _alpha_ppc():
    st.caption(
        "Bayesian posterior-predictive check for zero-structure fidelity: "
        "for each real sample, redraw its latent u from the model's own "
        "approximate posterior and resample counts many times, then compare "
        "the OBSERVED proportion of zeros (per taxon, per sample) against "
        "the resulting simulated interval. A well-fit model has most points "
        "near the diagonal, inside their interval.")
    if not models.torch_available():
        st.info("Needs **torch**, the model package, and the `outputs/` "
                "checkpoints — install torch to enable this.")
        return
    runs_meta = models.find_model_runs()
    if not runs_meta:
        st.info("No trained checkpoints (best_model.pt) found under `outputs/`.")
        return
    picked = cohort_picker(runs_meta, "alpha_ppc")
    if picked is None:
        return
    _, cohort = picked
    cohort = [r for r in cohort if models.generation_supported(r["model_type"])
             and not r.get("legacy_incompatible")]
    if not cohort:
        st.info("No generatable model in this cohort.")
        return
    cohort = sorted(cohort, key=lambda r: -float(r.get("mtime", 0.0)))
    rlabels = {f"{r['name']} [{models.nice_name(r['model_type'])}]": r for r in cohort}
    rlabel = st.selectbox("Model", list(rlabels), key="alpha_ppc_run")
    run = rlabels[rlabel]
    ref = run["path"]

    c0, c1, c2 = st.columns(3)
    n_batches = int(run.get("n_batches", -1))
    top_n_max = n_batches if n_batches > 0 else 16
    top_n = (c0.slider("Top batches", 1, top_n_max, min(top_n_max, 8),
                       key="alpha_ppc_topn") if top_n_max > 1 else top_n_max)
    cap = c1.slider("Cap / batch", 20, 300, 100, 20, key="alpha_ppc_cap",
                    help="Kept small: n_rep replicate decodes scale with "
                         "this x n_rep.")
    seed = c2.number_input("Seed", 0, 9999, 0, key="alpha_ppc_seed")
    n_rep = st.slider("Posterior-predictive replicates", 20, 500, 100, 20,
                      key="alpha_ppc_nrep",
                      help="More replicates = a steadier 95% interval "
                           "estimate, at proportional compute cost.")
    gate_on = st.checkbox("Apply zero-inflation gate to replicates", value=True,
                          key="alpha_ppc_gate")
    batch_ids = tuple(b for b, _, _ in models.top_batches(ref, int(top_n), "size", 0))
    fkw = model_filter_spec(ref, "alpha_ppc", batch_ids)

    try:
        result = models.posterior_predictive_zero_ppc(
            run["path"], ref, batch_ids, int(cap), int(seed), int(n_rep),
            apply_gate=gate_on, **fkw)
    except Exception as e:  # noqa: BLE001
        st.error(f"Posterior-predictive check failed: {e}")
        return

    col1, col2 = st.columns(2)
    with col1:
        fig1 = _ppc_scatter(result["otu_real"], result["otu_lo"], result["otu_hi"],
                            "Proportion of zeros per taxon", "proportion of zeros")
        show_plot(fig1, width="stretch")
    with col2:
        fig2 = _ppc_scatter(result["sample_real"], result["sample_lo"],
                            result["sample_hi"], "Proportion of zeros per sample",
                            "proportion of zeros")
        show_plot(fig2, width="stretch")

    otu_out = int(((result["otu_real"] < result["otu_lo"]) |
                   (result["otu_real"] > result["otu_hi"])).sum())
    samp_out = int(((result["sample_real"] < result["sample_lo"]) |
                    (result["sample_real"] > result["sample_hi"])).sum())
    st.caption(
        f"{otu_out}/{len(result['otu_real'])} taxa and {samp_out}/"
        f"{len(result['sample_real'])} samples fall outside their 95% "
        "posterior-predictive interval.")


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
    # filter state itself now has its own GLOBAL (per-source) preset, saved
    # inside model_filter_spec — this one only covers this page's own
    # batch-selection controls.
    preset_controls(models.run_source(cfg["ref"]), "alpha", [
        "alpha_sortby", "alpha_topn", "alpha_top_batch_min_n",
        "alpha_cap", "alpha_seed", "alpha_genmode", "alpha_ndraws"])
    metric = st.selectbox("Metric", ALPHA_METRICS, key="alpha_cmp_metric")
    show = st.radio("Show", ["both", "real only", "generated only"], horizontal=True,
                    key="alpha_cmp_show")
    try:
        real_a = None
        series = {}
        batch_labels = {}   # same keys as `series` -- per-sample batch, for "By batch"
        if show != "generated only":
            real_c, real_lab, _ = models.real_pooled(cfg["ref"], batch_ids, cfg["cap"],
                                                      cfg["seed"], **fkw)
            real_a = diversity.alpha_diversity(real_c)[metric].values
            series["real"] = real_a
            batch_labels["real"] = real_lab
        if show != "real only":
            # generation is batch-conditional and the per-batch count is
            # deterministic (cap-limited real count), so every model shares the
            # SAME per-sample batch labels -- fetch once, not per model.
            gen_lab = models.gen_batch_labels(cfg["ref"], batch_ids, cfg["cap"],
                                              cfg["seed"], n_draws=cfg["n_draws"],
                                              **fkw)
            for name, meta in cfg["runs"]:
                gen_c = models.gen_pooled(meta["path"], cfg["ref"], batch_ids,
                                          cfg["cap"], cfg["seed"],
                                          mode=cfg["gen_mode"],
                                          n_draws=cfg["n_draws"], **fkw)
                lab = f"{name} [{models.nice_name(meta['model_type'])}]"
                series[lab] = diversity.alpha_diversity(gen_c)[metric].values
                batch_labels[lab] = gen_lab
    except Exception as e:  # noqa: BLE001
        st.error(f"Generation failed: {e}")
        return
    if not series:
        st.warning("Nothing to show for the current selection."); return

    disp = st.radio("Display", ["Overlay (same plot)", "Separate plots",
                                "By group (boxplot)"],
                   horizontal=True, key="alpha_cmp_layout")
    if disp.startswith("By group"):
        md = models.cohort_metadata(cfg["ref"])
        batch_col = "batch_label" if "batch_label" in md.columns else "batch_idx"
        cat_cols = [c for c in (io.CMD_CAT_COLS + io.HMC_CAT_COLS)
                   if c in md.columns and c != batch_col]
        grp_cols = st.multiselect(
            "Group by (pick ≥1; multiple = combined groups)",
            ["batch"] + cat_cols, default=["batch"], key="alpha_cmp_grp",
            help="'batch' is the only column available for generated draws "
                 "(models aren't conditioned on phenotype metadata) — "
                 "picking any other column pools each model's generated "
                 "samples into a single group, while real samples are still "
                 "broken out by it.")
        if not grp_cols:
            grp_cols = ["batch"]
        only_batch = grp_cols == ["batch"]
        label = "batch" if only_batch else " x ".join(grp_cols)
        real_meta = (None if only_batch else
                    models.real_meta_pooled(cfg["ref"], batch_ids, cfg["cap"],
                                            cfg["seed"], **fkw))
        real_meta_cols = [batch_col if c == "batch" else c for c in grp_cols]

        def group_for(lab: str, vals: np.ndarray) -> np.ndarray:
            if only_batch:
                return np.asarray(batch_labels[lab])
            if lab == "real":
                return multi_group_values(real_meta, real_meta_cols).values
            return np.full(len(vals), "(generated — no phenotype)")

        df = pd.concat([
            pd.DataFrame({metric: vals, "group": group_for(lab, vals), "series": lab})
            for lab, vals in series.items()
        ], ignore_index=True)
        fig = px.box(df, x="group", y=metric, color="series", points=False,
                    title=f"{metric} by {label} — {show}",
                    category_orders={"series": list(series)})
        fig.update_xaxes(categoryorder="category ascending")
        show_box(fig, width=max(700, 90 * df["group"].nunique()))
    elif disp.startswith("Overlay"):
        from plotly.subplots import make_subplots
        labels = list(series)
        palette = px.colors.qualitative.Plotly
        colors, ci = {}, 0
        for lab in labels:
            if lab == "real":
                colors[lab] = models.REAL_COLOR
            else:
                colors[lab] = palette[ci % len(palette)]
                ci += 1
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                            row_heights=[0.4, 0.6], vertical_spacing=0.1)
        for lab in labels:
            fig.add_trace(go.Box(x=series[lab], name=lab, marker_color=colors[lab],
                                 boxpoints=False, showlegend=False),
                         row=1, col=1)
            fig.add_trace(go.Histogram(
                x=series[lab], name=lab, histnorm="probability density",
                opacity=0.55 if lab == "real" else 0.45, nbinsx=40,
                marker_color=colors[lab]), row=2, col=1)
        fig.update_layout(barmode="overlay", title=f"{metric}: {show}",
                          height=650)
        fig.update_xaxes(title_text=metric, row=2, col=1)
        fig.update_yaxes(title_text="density", row=2, col=1)
        show_plot(fig, width="stretch")
    else:
        labels = list(series)
        xmin = min(np.min(v) for v in series.values())
        xmax = max(np.max(v) for v in series.values())
        pad = 0.05 * (xmax - xmin or 1)
        xrange = [xmin - pad, xmax + pad]
        for lab in labels:
            is_real = lab == "real"
            color = models.REAL_COLOR if is_real else None
            fig = px.histogram(
                pd.DataFrame({metric: series[lab]}), x=metric, marginal="box",
                histnorm="probability density", nbins=40, title=lab,
                color_discrete_sequence=[color] if color else None)
            fig.update_xaxes(range=xrange)
            fig.update_layout(height=320, showlegend=False)
            show_plot(fig, width="stretch")

    # summary table: mean ± KS statistic vs real (KS column omitted when real
    # isn't fetched at all, i.e. Show = "generated only")
    from scipy.stats import ks_2samp
    rows = []
    for lab, vals in series.items():
        row = dict(series=lab, mean=np.mean(vals), std=np.std(vals))
        if real_a is not None:
            row["KS vs real (↓)"] = (ks_2samp(real_a, vals).statistic
                                     if lab != "real" else 0.0)
        rows.append(row)
    st.dataframe(pd.DataFrame(rows).set_index("series"),
                 width="stretch")


# ── Section: Beta diversity ───────────────────────────────────────────────────
def _dist(props: np.ndarray, name: str) -> np.ndarray:
    return diversity.DISTANCES[name](props)


def _ordination_axis_labels(method: str, frac: np.ndarray | None) -> dict:
    """PCoA gets its usual explained-variance axis labels; UMAP/t-SNE have no
    such analog, so their axes are just named after the method."""
    if frac is not None:
        return {"PCo1": f"PCo1 ({frac[0]*100:.1f}%)", "PCo2": f"PCo2 ({frac[1]*100:.1f}%)"}
    return {"PCo1": f"{method} 1", "PCo2": f"{method} 2"}


def _root_pcoa_coords(root_values: np.ndarray, display_idx: np.ndarray,
                      cap: int, seed: int, metric: str,
                      ordination: str) -> tuple[np.ndarray, np.ndarray | None]:
    """Ordinate a capped root matrix, returning coordinates for display rows."""
    display_idx = np.asarray(display_idx, dtype=int)
    if len(display_idx) == 0:
        return np.zeros((0, 2)), np.zeros(2)
    if len(display_idx) > cap:
        raise ValueError("display_idx must be capped before root ordination")
    rng = np.random.default_rng(seed)
    root_n = len(root_values)
    room = max(0, cap - len(display_idx))
    extra_pool = np.setdiff1d(np.arange(root_n), display_idx, assume_unique=False)
    if len(extra_pool) > room:
        extra_pool = rng.choice(extra_pool, room, replace=False)
    root_idx = np.concatenate([display_idx, extra_pool])
    coords, frac = diversity.ordinate(_dist(root_values[root_idx], metric), ordination)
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
    st.header("Beta diversity")
    c1, c2 = st.columns(2)
    metric = c1.radio("Distance", list(diversity.DISTANCES), horizontal=True,
                      key="beta_metric")
    ordination = c2.radio("Ordination", list(diversity.ORDINATIONS), horizontal=True,
                          key="beta_ordination",
                          help="PCoA is linear (axes are ranked, comparable across "
                               "runs since they carry explained variance). UMAP/t-SNE "
                               "are non-linear neighbor embeddings of the same "
                               "distance matrix — better at separating local "
                               "clusters, but axes have no meaning/scale and are "
                               "not comparable across recomputations.")
    tab_real, tab_models = ((st.container(), None) if MODEL_FREE else
                            st.tabs(["Real ordination (by batch)", "Real vs models"]))

    with tab_real:
        _beta_real(metric, ordination)
    if tab_models is not None:
        with tab_models:
            _beta_models(metric, ordination)


def _beta_real(metric: str, ordination: str):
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
    n_batches_avail = ds["meta"][batch_col].nunique()
    top_n_max_beta = max(1, n_batches_avail)
    if top_n_max_beta <= 1:
        sc2.caption(f"Default top N: {top_n_max_beta} (only {top_n_max_beta} available)")
        default_n = top_n_max_beta
    else:
        default_n = sc2.slider("Default top N", 1, top_n_max_beta,
                               default_top_batches(n_batches_avail, source),
                               key="beta_batch_topn", on_change=_resync_top_n_batches,
                               help="cMD defaults to ALL batches; HMC to the top 10% "
                                    "above 16 batches (the picker below caps "
                                    "the ordination sample either way).")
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

    preview_keep = np.ones(len(meta), dtype=bool)
    if chosen:
        preview_keep &= meta[batch_col].astype(str).isin(set(chosen)).values
    if fcol != "(none)" and fvals:
        preview_keep &= meta[fcol].astype("string").fillna("NA").isin(set(fvals)).values
    if sel_dis:
        preview_keep &= oh_full[sel_dis].any(axis=1).values
    preview_keep &= (rich >= r_lo) & (rich <= r_hi)
    preview_keep &= batch_level_mask(meta, batch_col, presence_filters, disease_col,
                                     min_batch_n, combine)
    filter_count_summary(meta, preview_keep, batch_col, "Current beta selection")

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
    # UMAP's graph build is much heavier than PCoA — clamp its input harder so a
    # many-batch cohort (HMC) doesn't crash the browser/laptop.
    if ordination == "UMAP":
        cap = min(cap, 1200)
    basis_opts = ["Global filtered data", "Global root cohort"]
    if mode.startswith("Separate"):
        basis_opts.append("Separate per batch")
    pcoa_basis = st.radio(
        "Ordination basis",
        basis_opts,
        horizontal=True,
        key="beta_real_pcoa_basis",
        help="Filtered fits one ordination on the plotted selection. Root fits on "
             "the broader root cohort before plot filters, while displaying "
             "only the plotted points. Separate recomputes the ordination per batch.")

    keep = preview_keep
    display_idx = np.flatnonzero(keep)
    if len(display_idx) == 0:
        st.warning("No samples for the current selection.")
        return
    if len(display_idx) > cap:
        # stratified across batches so the ordination sees a REPRESENTATIVE slice of
        # all selected batches (not just the largest) — and stays UMAP-safe.
        b_lab = root_meta.iloc[display_idx][batch_col].astype(str).values
        display_idx = display_idx[_stratified_subsample(b_lab, cap, seed=0)]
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
            coords, frac = _root_pcoa_coords(root_props.values, display_idx, cap, 0,
                                             metric, ordination)
        else:
            coords, frac = diversity.ordinate(_dist(props.values, metric), ordination)
        plot = pd.DataFrame({"PCo1": coords[:, 0], "PCo2": coords[:, 1],
                             legend_col: plot_color})
        fig = px.scatter(plot, x="PCo1", y="PCo2", color=legend_col,
                         **scatter_kwargs,
                         title=f"{ordination} ({metric}) — {len(plot)} samples",
                         labels=_ordination_axis_labels(ordination, frac))
        fig.update_traces(marker=dict(size=6, opacity=0.75))
        show_plot(fig, width="stretch")
    else:
        bvals = meta[batch_col].astype(str).values
        frames = []
        if pcoa_basis == "Global root cohort":
            coords, _ = _root_pcoa_coords(root_props.values, display_idx, cap, 0,
                                          metric, ordination)
            for bv in pd.unique(bvals):
                m = bvals == bv
                if m.sum() < 3:
                    continue
                frames.append(pd.DataFrame({
                    "PCo1": coords[m, 0], "PCo2": coords[m, 1],
                    "batch": bv, legend_col: np.asarray(plot_color)[m]}))
        elif pcoa_basis.startswith("Global"):
            coords, _ = diversity.ordinate(_dist(props.values, metric), ordination)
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
                coords, _ = diversity.ordinate(_dist(props.values[m], metric), ordination)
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
                         title=f"Per-batch {ordination} ({metric})")
        fig.update_traces(marker=dict(size=5, opacity=0.75))
        fig.update_yaxes(matches=None).update_xaxes(matches=None)
        show_plot(fig, width="stretch")


def _beta_models(metric: str, ordination: str):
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
    # filter state itself now has its own GLOBAL (per-source) preset, saved
    # inside model_filter_spec — this one only covers this page's own
    # batch-selection controls.
    preset_controls(models.run_source(cfg["ref"]), "beta_models", [
        "beta_sortby", "beta_topn", "beta_top_batch_min_n", "beta_cap",
        "beta_seed", "beta_genmode", "beta_ndraws"])
    md_all = models.cohort_metadata(cfg["ref"])
    cat_cols = [c for c in (io.CMD_CAT_COLS + io.HMC_CAT_COLS) if c in md_all.columns]

    c1, c2 = st.columns(2)
    layout = c1.radio("Layout", ["Separate per model", "Combined (shared ordination)"],
                      key="beta_cmp_layout", horizontal=True,
                      help="Separate = one PCoA per model (axes not comparable across "
                           "panels). Combined = all models + real co-embedded in ONE "
                           "ordination so positions are directly comparable.")
    colour_by = c2.multiselect(
        "Colour points by", ["real vs generated", "batch"] + cat_cols,
        default=["real vs generated"], key="beta_cmp_colour",
        help="Pick one OR MORE. 'batch' colours BOTH real and generated by study. "
             "Metadata columns (composited if several, e.g. disease × country) "
             "colour the REAL points; generated stay one series. Ignored in the "
             "Combined-by-model layout.")
    combined = layout.startswith("Combined")
    basis_opts = ["Global filtered data", "Global root cohort"]
    if not combined:
        basis_opts.append("Separate per model")
    pcoa_basis = st.radio(
        "Ordination basis",
        basis_opts,
        horizontal=True,
        key="beta_cmp_pcoa_basis",
        help="Filtered fits one ordination on plotted real + generated samples. "
             "Root adds unfiltered root-cohort real/generated samples to the "
             "basis, while displaying only the plotted points. Separate "
             "recomputes the ordination inside each model panel.")
    _sel = [c for c in colour_by if c != "real vs generated"]
    is_batch = _sel == ["batch"]          # batch alone → colour BOTH sides by study
    by_attr = len(_sel) > 0
    _metacols = [c for c in _sel if c != "batch"]
    hue_col = (shade_hue_control(st, ["batch"] + cat_cols, _metacols[0],
                                 "beta_cmp_shadehue")
               if (by_attr and not is_batch and len(_metacols) == 1) else None)
    split = st.checkbox(
        "Show real and generated as separate panels (vs overlaid in one)",
        value=False, key="beta_cmp_split",
        help="Off = real + generated points share the same panel (current "
             "behaviour). On = each gets its own panel, so dense overlapping "
             "point clouds don't obscure each other.")
    show = st.radio("Show", ["both", "real only", "generated only"], horizontal=True,
                    key="beta_cmp_show",
                    help="Restricts the SCATTER PLOT to just real or just generated "
                         "points. The ordination geometry and the within-real/real↔gen "
                         "gap table below are unaffected — both still need real + "
                         "generated to be meaningful.")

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
        if is_batch:
            real_lab = rm["batch_label"].astype("string").fillna("NA").values[ridx]
        else:
            real_lab = _cap_cats(multi_color_labels(rm, _sel, "real", len(rm))[ridx])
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
                                      cfg["cap"], cfg["seed"],
                                      mode=cfg["gen_mode"],
                                      n_draws=cfg["n_draws"], **fkw)  # ≠ blank tab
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
                cfg["ref"], batch_ids, cfg["cap"], cfg["seed"],
                n_draws=cfg["n_draws"], **fkw)[gi]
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
            st.warning(f"Could not add root real samples to the ordination basis: {e}")
        for name, meta in cfg["runs"]:
            lab = f"{Path(name).name} [{models.nice_name(meta['model_type'])}]"
            try:
                root_gen_c = models.gen_pooled(meta["path"], cfg["ref"], batch_ids,
                                               cfg["cap"], cfg["seed"],
                                               mode=cfg["gen_mode"],
                                               n_draws=cfg["n_draws"])
                root_gen_p = models.counts_to_props(root_gen_c)
                if len(root_gen_p) > GEN_MAX:
                    root_gen_p = root_gen_p[
                        rng.choice(len(root_gen_p), GEN_MAX, replace=False)]
                if len(root_gen_p):
                    basis_parts.append(root_gen_p)
            except Exception as e:  # noqa: BLE001
                st.warning(f"Could not add root generated samples for **{lab}**: {e}")
        display_parts = [real_p] + [gp for _, gp, _ in gens]
        coords_all, _ = diversity.ordinate(
            _dist(np.vstack(basis_parts + display_parts), metric), ordination)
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
            coords, _ = diversity.ordinate(D, ordination)
        source = sum(([nm] * len(p) for nm, p, _ in parts), [])
        df = pd.DataFrame({"PCo1": coords[:, 0], "PCo2": coords[:, 1], "source": source})
        if is_batch:                               # colour by batch, symbol by source
            df["batch"] = np.concatenate([real_lab] + [gb for _, _, gb in gens])
        if show != "both":
            df = df[(df["source"] == "real") if show == "real only"
                    else (df["source"] != "real")].reset_index(drop=True)
        if is_batch:
            fig = px.scatter(df, x="PCo1", y="PCo2", color="batch",
                             symbol=None if split else "source",
                             facet_row="source" if split else None,
                             category_orders={"batch": io.grouped_category_order(df["batch"])},
                             color_discrete_map=colors.stable_discrete_colors(df["batch"]),
                             title=f"{ordination} ({metric}) — shared ordination, by batch "
                                   f"({show})")
        else:
            fig = px.scatter(df, x="PCo1", y="PCo2", color="source",
                             facet_row="source" if split else None,
                             color_discrete_map={"real": models.REAL_COLOR},
                             category_orders={"source": io.grouped_category_order(df["source"])},
                             title=f"{ordination} ({metric}) — {show} (shared ordination)")
        fig.update_traces(marker=dict(size=5, opacity=0.5))
        if split:
            fig.update_yaxes(matches="y").update_xaxes(matches="x")
            fig.update_layout(height=300 * df["source"].nunique())   # one row per source
        show_plot(fig, width="stretch")
        nr = len(real_p)
        rr = D[:nr, :nr][np.triu_indices(nr, 1)].mean()
        rows, off = [], nr
        for lab, gp, _ in gens:
            ng = len(gp)
            rows.append({"model": lab, f"{metric} within-real": rr,
                         f"{metric} real↔gen": D[:nr, off:off + ng].mean(),
                         "gap (↓)": abs(D[:nr, off:off + ng].mean() - rr)})
            off += ng
        if show != "both":
            st.caption("Table below always compares the full real + generated "
                       "samples, regardless of the Show filter above.")
        st.dataframe(pd.DataFrame(rows).set_index("model"), width="stretch")
        return

    # ── SEPARATE: one PCoA panel per model ──────────────────────────────────────
    global_real_coords = None
    global_gen_coords: dict[str, np.ndarray] = {}
    if pcoa_basis == "Global root cohort":
        global_real_coords, global_gen_coords = _root_model_basis_coords()
    elif pcoa_basis.startswith("Global"):
        parts = [("real", real_p, None)] + gens
        stack = np.vstack([p for _, p, _ in parts])
        coords_all, _ = diversity.ordinate(_dist(stack, metric), ordination)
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
            coords, _ = diversity.ordinate(D, ordination)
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
    if show != "both":
        plot = plot[plot["kind"] == ("real" if show == "real only" else "generated")
                    ].reset_index(drop=True)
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
        # per model. Two facet rows, so a fixed two-row height reads well (one row
        # when the Show filter above restricts to just real or just generated).
        fig = px.scatter(plot, x="PCo1", y="PCo2", color="colour",
                         category_orders={"colour": colour_order},
                         facet_row="kind", facet_col="model", color_discrete_map=cmap,
                         height=320 * plot["kind"].nunique(),
                         title=f"{ordination} ({metric}) — {show}"
                               + (f" (coloured by {colour_by})" if by_attr else ""))
    else:
        fig = px.scatter(plot, x="PCo1", y="PCo2", color="colour",
                         symbol="kind" if by_attr else None,
                         category_orders={"colour": colour_order},
                         facet_col="model", facet_col_wrap=3, color_discrete_map=cmap,
                         title=f"{ordination} ({metric}) — {show}"
                               + (f" (coloured by {colour_by})" if by_attr else ""))
    fig.update_traces(marker=dict(size=5, opacity=0.6))
    fig.update_yaxes(matches=None).update_xaxes(matches=None)
    show_plot(fig, width="stretch")
    if show != "both":
        st.caption("Table below always compares the full real + generated "
                   "samples, regardless of the Show filter above.")
    st.dataframe(pd.DataFrame(gaps).set_index("model"), width="stretch")


# ── Section: Trees ────────────────────────────────────────────────────────────
def page_trees():
    st.header("Phylogenetic / Taxonomic trees")
    source_opts = (["Generic (prevalence slider)"] if not models.torch_available()
                  else ["Generic (prevalence slider)", "Match a trained run"])
    source = st.radio("Tree source", source_opts, horizontal=True, key="tree_source",
                      help="'Match a trained run' rebuilds the exact tree that "
                           "run's own training pipeline pruned to — its taxa can "
                           "differ from the generic slider below whenever the "
                           "run's cohort has exclude_studies/row_filter/"
                           "batch_presence_filters set.")

    if source == "Match a trained run":
        if st.button("🔄 Rescan checkpoints", key="tree_rescan"):
            models.clear_run_caches()
            st.rerun()
        runs_meta = models.find_model_runs()
        if CMD_ONLY:
            runs_meta = [r for r in runs_meta if r["source"] != "hmc"]
        if not runs_meta:
            st.info("No trained checkpoints (best_model.pt) found under `outputs/`.")
            return
        picked_cohort = cohort_picker(runs_meta, "tree")
        _, cohort = picked_cohort
        name2run = {r["name"]: r for r in cohort}
        run_names = sorted(name2run, key=lambda n: -name2run[n]["mtime"])
        def _tree_run_label(n: str) -> str:
            dedup = models.dedup_tag(name2run[n])
            return (f"{n}  [{models.nice_name(name2run[n]['model_type'])}]"
                    + (f"  ·  ⚠️ {dedup}" if dedup else "")
                    + f"  ·  trained {name2run[n]['trained_at']}")

        run_name = st.selectbox(
            "Model run", run_names, key="tree_run", format_func=_tree_run_label)
        try:
            tree, taxa = trees.run_tree(name2run[run_name]["path"])
        except Exception as e:  # noqa: BLE001
            st.error(f"Failed to build tree: {e}")
            return
        title = f"{run_name} — {len(taxa)} taxa (this run's exact cohort)"
    else:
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
    show_plot(trees.tree_figure(tree, title), width="stretch")


# ── Section: Training curves ──────────────────────────────────────────────────
def page_training():
    st.header("Training curves")
    if st.button("Rescan runs", key="training_rescan"):
        runs.load_history.clear()
        if models.torch_available():
            models.clear_run_caches()
        st.rerun()
    found = runs.find_runs()
    if not found:
        st.info("No training_history.csv found under outputs/.")
        return
    found = sorted(found, key=lambda r: r["mtime"], reverse=True)

    # Cohort filter narrows the run list to ones sharing taxa/batches, the same
    # grouping as the model-comparison pages' Cohort picker -- needs torch to
    # read each checkpoint's config, so it degrades gracefully without it.
    if models.torch_available():
        model_runs = {r["name"]: r for r in models.find_model_runs()}
        cohort_runs = [model_runs[r["name"]] for r in found if r["name"] in model_runs]
        picked_cohort = cohort_picker(cohort_runs, "training") if cohort_runs else None
        if picked_cohort:
            cohort_names = {r["name"] for r in picked_cohort[1]}
            found = [r for r in found if r["name"] in cohort_names]
    else:
        st.caption("Install torch to filter runs by cohort.")

    names = [r["name"] for r in found]
    by_name = {r["name"]: r for r in found}
    run_key = "training_runs"
    auto_key = "training_runs_auto_latest"
    previous_auto = st.session_state.get(auto_key)
    if run_key not in st.session_state:
        st.session_state[run_key] = [names[0]]
    else:
        picked_runs = [n for n in st.session_state[run_key] if n in by_name]
        if not picked_runs or (previous_auto and picked_runs == [previous_auto]):
            picked_runs = [names[0]]
        st.session_state[run_key] = picked_runs
    st.session_state[auto_key] = names[0]
    def _curve_run_label(n: str) -> str:
        # find_run_dirs() is torch-free (no config parsed) -- fall back to the
        # run-NAME convention (same "_ops_" tag_prefix model_comparison_controls'
        # own _run_set() checks) rather than loading a checkpoint just for this.
        dedup = "1 obs/subj" if "_ops_" in Path(n).name else ""
        return (f"{n}" + (f"  ·  ⚠️ {dedup}" if dedup else "") + "  ·  trained "
                f"{datetime.fromtimestamp(by_name[n]['mtime']):%Y-%m-%d %H:%M}")

    picked = st.multiselect(
        "Runs", names, key=run_key, format_func=_curve_run_label)
    if not picked:
        return

    # the training script's own saved training_curve.png (Total Loss /
    # Reconstruction / KL / z-u Penalty panels) already has the rich
    # per-run breakdown -- show it by default for each picked run, rather
    # than asking the user to dig it up on the Evaluation plots page.
    for n in picked:
        png = Path(by_name[n]["path"]) / "training_curve.png"
        if png.exists():
            st.image(str(png), caption=n, width="stretch")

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
    show_plot(fig, width="stretch")

    st.subheader("Final-epoch metrics")
    summary = pd.DataFrame({n: h.iloc[-1] for n, h in histories.items()}).T
    st.dataframe(summary[[c for c in metrics if c in summary.columns]],
                 width="stretch")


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
            st.image(p, caption=p.split("/")[-1], width="stretch")

    csvs = runs.find_csvs(str(runs.OUTPUTS_DIR / chosen["folder"]))
    if csvs:
        st.subheader("CSV summaries in this folder")
        csv = st.selectbox("CSV", csvs, key="eval_csv",
                           format_func=lambda p: Path(p).name)
        st.dataframe(pd.read_csv(csv), width="stretch")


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

    st.markdown("**Covariate** — the model conditions on the batch (`s_n`) only")
    c1, c2, c3 = st.columns(3)
    batch_col = c1.selectbox(
        "batch_col (s_n — the one modelled covariate)", cat_cols,
        index=cat_cols.index(base.get("batch_col")) if base.get("batch_col")
        in cat_cols else 0, key="train_batchcol")
    UNCOND = "(none — unconditional)"
    pheno_opts = [UNCOND] + cat_cols
    cur_label = base.get("label_col")
    label_col = c2.selectbox(
        "label_col (phenotype — METADATA ONLY)", pheno_opts,
        index=pheno_opts.index(cur_label) if cur_label in pheno_opts else 0,
        key="train_labelcol",
        help="Carried into bundle metadata so the dashboard can colour, filter "
             "and score by it. The model never conditions on it.")
    unconditional = c3.checkbox(
        "unconditional_sn", bool(base.get("unconditional_sn", False)),
        key="train_uncond",
        help="Drop covariate conditioning entirely: no u→z module, level-1 "
             "encoder and gate. Forced on for single-study cohorts.")

    st.markdown("**Model(s) + objective**")
    c4, c5, c6 = st.columns(3)
    ALL_MODELS = ["tree", "flat", "dm_tree", "dm_flat",
                  "ltn_cov", "ln_cov", "mbgan"]
    # MB-GAN has its own adversarial training entrypoint.
    SCRIPT_BY_MODEL = {"mbgan": "experiments/train_mbgan.py"}
    default_model = base.get("model", "tree")
    models_sel = c4.multiselect(
        "model(s) — select multiple to launch one job each", ALL_MODELS,
        default=[default_model] if default_model in ALL_MODELS else ["tree"],
        key="train_model")
    with st.expander("What's different about each model?"):
        for m in ALL_MODELS:
            st.markdown(f"- **{m}** — {MODEL_NOTES[m]}")
    uz_disabled = bool(unconditional)
    _UZ = ["xattn1", "mhattn", "attention", "film", "linear", "mlp"]
    _cur_uz = base.get("uz_type", "xattn1")
    uz_type = c5.selectbox(
        "uz_type — the u→z BATCH conditioner", _UZ,
        index=_UZ.index(_cur_uz) if _cur_uz in _UZ else 0, key="train_uztype",
        help="Cross-attention (xattn1 / mhattn) is the project default for "
             "learning the batch effect. Inactive when unconditional.",
        disabled=uz_disabled)
    _LM = ["elbo", "elbo_mrvi"]
    _cur_lm = base.get("loss_mode", "elbo")
    loss_mode = c6.selectbox(
        "loss_mode", _LM, index=_LM.index(_cur_lm) if _cur_lm in _LM else 0,
        key="train_lossmode",
        help="'elbo' = recon + β·(kl_u + kl_subj). 'elbo_mrvi' adds "
             "β·kl_z_weight·kl_z, the MrVI penalty on the covariate residual "
             "eps = z − z_base.")
    kl_z_weight = c6.number_input("kl_z_weight (elbo_mrvi only)", 0.0, 50.0,
                                  float(base.get("kl_z_weight", 1.0)), 0.5,
                                  key="train_klz",
                                  disabled=uz_disabled or loss_mode != "elbo_mrvi")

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
    # train_treevae.py, so they must travel via the config file. Retired keys
    # (batch_mode/decoder_type/zb_penalty_weight/adv_batch_weight) are stripped
    # from the base so an older config can still be used as a starting point.
    per_model_out_dir = {
        m: (out_dir_base if len(models_sel) == 1 else f"{out_dir_base}_{m}")
        for m in models_sel
    }
    derived_by_model = {}
    for m in models_sel:
        d = dict(base)
        d.pop("batch_mode", None); d.pop("decoder_type", None)
        d.pop("zb_penalty_weight", None); d.pop("adv_batch_weight", None)
        d.update(model=m, batch_col=batch_col,
                 label_col=(None if label_col == UNCOND else label_col),
                 unconditional_sn=bool(unconditional),
                 loss_mode=loss_mode,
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
            script = SCRIPT_BY_MODEL.get(m, "experiments/train_treevae.py")
            cmd = ["python", script, "--config", str(cfg_path)]
            cmd += ["--device", "cpu"]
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
    st.dataframe(table, width="stretch", hide_index=True)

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
    st.caption("Every trained run under `outputs/` (has a best_model.pt), **newest "
               "first** — this table is the answer to \"what did I just train?\". "
               "The analysis pages reach the same runs via their picker's "
               "**Browse by → Recently trained** mode. Use **Rescan** to pick up "
               "models trained since the dashboard loaded, or delete runs you no "
               "longer need.")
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
        "notes": MODEL_NOTES.get(meta.get(r["path"], {}).get("model_type"), "—"),
    } for r in rows])
    st.dataframe(table, width="stretch", hide_index=True,
                column_config={"notes": st.column_config.TextColumn(width="large")})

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


def _latent_methods() -> list[str]:
    """Embedding methods offered for latent (Euclidean) point-clouds on the u/z and
    z/v tabs: PCA always, plus the same nonlinear embedders the Beta tab exposes —
    UMAP only when its (heavy, numba) dependency imports cleanly, t-SNE always."""
    methods = ["PCA"]
    if getattr(diversity, "_UMAP_OK", False):
        methods.append("UMAP")
    methods.append("t-SNE")
    return methods


def _latent_embed_2d(Xr, Xg, method: str, seed: int = 42):
    """Embed a real (``Xr``) and generated (``Xg``) latent cloud — either may be
    empty — into ONE shared 2-D frame. Returns ``(coords_r, coords_g, suffix)``
    where ``suffix`` annotates the plot title.

    PCA keeps the existing behaviour: fit on the real cloud (or generated when real
    is absent) and PROJECT the other onto those axes, so the two are directly
    comparable and the suffix carries explained variance. UMAP/t-SNE have no linear
    out-of-sample projection, so real+generated are stacked and embedded JOINTLY on
    their Euclidean distance matrix — the nonlinear analog of a shared PCA frame,
    matching how the Beta tab shares one ordination across real vs models."""
    from scipy.spatial.distance import pdist, squareform
    Xr = np.asarray(Xr, float)
    Xg = np.asarray(Xg, float)
    if method == "PCA":
        cr = np.zeros((0, 2))
        cg = np.zeros((0, 2))
        frac = np.zeros(2)
        fit = None
        if len(Xr):
            cr, frac, fit = _pca2(Xr)
        if len(Xg):
            cg, frac, fit = _pca2(Xg, fit)   # reuse real's axes when fit is set
        return cr, cg, f"PC1 {frac[0] * 100:.0f}% · PC2 {frac[1] * 100:.0f}%"
    # nonlinear (UMAP / t-SNE): joint embedding, no separate projection
    stack = np.vstack([a for a in (Xr, Xg) if len(a)])
    coords, _ = diversity.ordinate(squareform(pdist(stack, metric="euclidean")),
                                   method)
    nr = len(Xr)
    return coords[:nr], coords[nr:], f"{method} (shared embedding)"


def _eps_scale_control() -> float:
    """λ slider: rescale the u→z batch residual at INFERENCE.

        eps = uz(u, s)      the batch effect this model learned
        z   = u + λ·eps

    λ=0 gives the batch-free latent exactly (z == u), λ=1 the trained model
    untouched, λ>1 an exaggerated batch effect.  Every panel on this page reads
    z, so the whole page — PCA overlay, classifier AUC, silhouettes, the
    batch×batch counterfactual matrix — responds live.

    NOT a substitute for `kl_z_weight`.  That is a TRAINING-time term in the
    objective and is baked into the weights; changing it requires retraining and
    would alter what the model learned, whereas this alters only how much of the
    learned residual is applied.  The caption says so on-screen, because a slider
    that silently implied otherwise would be worse than no slider.
    """
    c1, c2 = st.columns([3, 1])
    with c1:
        lam = st.slider(
            "Batch-effect strength λ  —  z = u + λ·eps", 0.0, 2.0,
            value=float(st.session_state.get("latent_eps_scale", 1.0)),
            step=0.05, key="latent_eps_scale",
            help="Scales the learned u→z residual at inference. 0 = batch-free "
                 "(z collapses to u), 1 = the model as trained, >1 exaggerates "
                 "the batch effect. This is a VIEW transform on a fixed "
                 "checkpoint — it does NOT change kl_z_weight, which is a "
                 "training-time penalty baked into the weights.")
    with c2:
        st.markdown("<div style='height:1.9em'></div>", unsafe_allow_html=True)
        if st.button("Reset λ = 1", key="latent_eps_reset",
                     disabled=(lam == 1.0), use_container_width=True):
            st.session_state["latent_eps_scale"] = 1.0
            st.rerun()
    if lam != 1.0:
        note = ("λ = 0 — showing the BATCH-FREE latent: z is exactly u, so any "
                "batch structure still visible is inherited from the composition, "
                "not from conditioning."
                if lam == 0.0 else
                f"λ = {lam:.2f} — the learned batch effect is scaled "
                f"{'down' if lam < 1 else 'up'} by {lam:.2f}×. Not a retrain: the "
                f"checkpoint is unchanged.")
        st.info(note)
    return float(lam)


# ── Section: Latent space (u / z) ─────────────────────────────────────────────
def page_latent():
    st.header("Latent space")
    st.caption(
        "Everything about the latent, in one place: the batch-corrected space, the "
        "batch effect on it, and how faithfully generation reproduces it.\n\n"
        "**u** = the encoder posterior mean — BATCH-CORRECTED by construction, since "
        "the encoder is FiLM-conditioned on the batch and the decoder never sees it. "
        "**z** = u + the u→z cross-attention residual = the batch-SPECIFIC latent. "
        "The batch is the only modelled covariate; phenotype columns (disease, age, …) "
        "are metadata here — available to colour, filter and score by, never "
        "conditioned on. **Estimated** latents mean real and generated counts are run "
        "back through the same encoder, so the two are directly comparable.")
    cfg = model_comparison_controls("latent")
    if not cfg:
        return
    runs_lat = [(n, m) for n, m in cfg["runs"]
                if models.latent_supported(m["model_type"])]
    if not runs_lat:
        unsupported = sorted({models.nice_name(m["model_type"])
                              for _, m in cfg["runs"]})
        st.info("Pick a **Tree**, **Flat**, or **DM** VAE run — u/z latents "
                f"aren't defined for {', '.join(unsupported)}.")
        return

    batch_ids = tuple(b for b, _, _ in
                      models.top_batches(cfg["ref"], cfg["top_n"],
                                         cfg["sort_by"], cfg["batch_min_n"]))
    fkw = model_filter_spec(cfg["ref"], "latent", batch_ids)
    md_all = models.cohort_metadata(cfg["ref"])
    cat_cols = [c for c in (io.CMD_CAT_COLS + io.HMC_CAT_COLS) if c in md_all.columns]

    eps_scale = _eps_scale_control()
    fkw = dict(fkw, eps_scale=eps_scale)

    tab_pca, tab_c2st, tab_bf, tab_eff = st.tabs(
        ["PCA (real vs generated)", "Predict covariate (classifier test)",
         "Batch-free space", "Batch effect"])
    with tab_pca:
        _latent_pca_tab(cfg, runs_lat, batch_ids, fkw, md_all, cat_cols)
    with tab_c2st:
        _latent_c2st_tab(cfg, runs_lat, batch_ids, fkw, md_all, cat_cols)
    with tab_bf:
        _latent_batchfree_tab()
    with tab_eff:
        _latent_effect_tab(runs_lat, cfg, eps_scale)


def _latent_effect_tab(runs_lat, cfg, eps_scale: float = 1.0):
    """Per-batch magnitude of the u→z residual + a clustering of the batch
    signatures — what the retired Batch (z/v) page used to show, now expressed on
    the single covariate that actually exists.

    ``eps_scale`` (the page's λ) multiplies the signature matrix, which is exactly
    consistent with the rest of the page: under z = u + λ·eps the effective
    residual IS λ·eps, so its magnitude scales by λ. Note the CLUSTERING is
    unchanged by λ — a uniform scaling cannot reorder batches — so only the
    magnitudes move, which is the honest behaviour."""
    import numpy as np
    import matplotlib.pyplot as plt

    st.caption(
        "The batch acts on the latent through the u→z residual **eps = z − u**. "
        "Its magnitude per study is the batch-effect size the model learned; the "
        "signature matrix (mean eps induced by each batch over a shared reference "
        "population of u draws, MrVI's counterfactual convention) clusters studies "
        "by *how* they shift composition. A near-zero eps everywhere means the "
        "covariate collapsed — check `val_zu_penalty` on the Training curves page.")

    for name, meta in runs_lat:
        lab = f"{Path(name).name} [{models.nice_name(meta['model_type'])}]"
        st.subheader(lab)
        try:
            model, _mt = models._model(meta["path"], cfg["ref"])
            _, bundle = models._bundle(cfg["ref"])
            from treevae.model import covariate_effect_matrix
            eff = covariate_effect_matrix(model)
            if eff is not None and eps_scale != 1.0:
                eff = eff * float(eps_scale)
        except Exception as e:  # noqa: BLE001
            st.warning(f"Skipped **{lab}** — {e}")
            continue
        if eff is None:
            st.info("Unconditional model — no covariate residual to show.")
            continue
        E = eff.numpy()
        md = bundle["metadata"]
        idx2lab = (md.groupby("batch_idx")["batch_label"].first().to_dict()
                   if "batch_label" in md.columns else {})
        names = [str(idx2lab.get(i, i)) for i in range(E.shape[0])]
        norms = np.linalg.norm(E, axis=1)
        order = np.argsort(norms)[::-1]

        c1, c2 = st.columns([2, 3])
        with c1:
            fig, ax = plt.subplots(figsize=(5, max(2.5, 0.28 * len(order))))
            ax.barh(range(len(order)), norms[order], color="#3b75af")
            ax.set_yticks(range(len(order)))
            ax.set_yticklabels([names[i] for i in order], fontsize=7)
            ax.invert_yaxis(); ax.set_xlabel("‖eps_b‖  (batch effect size)")
            fig.tight_layout(); st.pyplot(fig); plt.close(fig)
        with c2:
            if len(order) > 2:
                D = np.linalg.norm(E[:, None, :] - E[None, :, :], axis=-1)
                fig, ax = plt.subplots(figsize=(5.6, 5))
                im = ax.imshow(D, cmap="magma")
                ax.set_xticks(range(len(names)))
                ax.set_xticklabels(names, rotation=90, fontsize=6)
                ax.set_yticks(range(len(names)))
                ax.set_yticklabels(names, fontsize=6)
                ax.set_title("batch × batch counterfactual distance ‖eps_i − eps_j‖")
                fig.colorbar(im, ax=ax, shrink=0.8)
                fig.tight_layout(); st.pyplot(fig); plt.close(fig)
            else:
                st.info("Need ≥3 batches for the counterfactual distance matrix.")
        st.dataframe(pd.DataFrame({"batch": [names[i] for i in order],
                                   "eps_norm": np.round(norms[order], 4)}),
                     hide_index=True, height=240)


def _latent_pca_tab(cfg, runs_lat, batch_ids, fkw, md_all, cat_cols):
    # Generation mode (vamp/prior) is the shared, per-page control from
    # model_comparison_controls("latent") — one choice for every tab on this
    # page, not a duplicate local radio.
    gen_mode = cfg["gen_mode"]
    c2, c3, c4 = st.columns(3)
    colour_by = c2.multiselect("Colour by", ["real vs generated", "batch"] + cat_cols,
                               default=["real vs generated"], key="latent_colour",
                               help="Pick one OR MORE variables — multiple metadata "
                                    "columns are composited into one colour (e.g. "
                                    "disease × country); symbol marks real vs gen.")
    show = c3.radio("Show", ["both", "real only", "generated only"], horizontal=True,
                    key="latent_show")
    _sel_cols = [c for c in colour_by if c not in ("real vs generated", "batch")]
    by_attr = any(c != "real vs generated" for c in colour_by)
    # shade-hue (a 2nd colour dimension) only makes sense with a SINGLE metadata
    # variable; a multi-select 'Colour by' already composites several at once.
    hue_col = (shade_hue_control(c4, ["batch"] + cat_cols, _sel_cols[0],
                                 "latent_shadehue") if len(_sel_cols) == 1 else None)
    cm1, cm2 = st.columns([1, 3])
    method = cm1.radio("Embedding", _latent_methods(), horizontal=True,
                       key="latent_method",
                       help="PCA is linear — fit on real, generated projected onto "
                            "the same axes (explained variance in the title). "
                            "UMAP/t-SNE are nonlinear and embed real+generated "
                            "JOINTLY on their Euclidean distance, so positions are "
                            "shared but carry no variance/axis meaning.")
    separate = st.checkbox(
        "Separate real / generated into stacked panels", key="latent_separate",
        help="Instead of overlaying real (blue) and generated (red) on one "
             "scatter, show them one above the other on the SAME embedding axes — "
             "much easier to see each cloud when they overplot.")
    # PLOT-LEVEL CAP, separate from the "Cap / batch" control above. That one
    # bounds sampling PER BATCH, so on a many-batch cohort the TOTAL still scales
    # with the batch count: HMC at 390 batches x 300/batch is 117k real + 117k
    # generated, per panel, per model — enough to hang the browser on the scatter
    # and, for UMAP/t-SNE (which embed real+generated jointly), to never finish.
    # Beta diversity already bounds its ordination this way (REAL_MAX/GEN_MAX).
    max_pts = cm2.select_slider(
        "Max points per side (real / generated)", [500, 1000, 2000, 4000, 8000, 20000],
        value=4000, key="latent_max_pts",
        help="Applied AFTER the per-batch cap and the filters, stratified across "
             "batches so every selected batch stays represented instead of the "
             "largest ones crowding the rest out. Raise it for a denser cloud; "
             "UMAP/t-SNE get slow above a few thousand points.")

    def _series(md, src, n):
        return multi_color_labels(md, colour_by, src, n)

    def _cap_side(X1, X2, md, cap):
        """Subsample a row-aligned (u, z, metadata) triple to ``cap`` rows,
        stratified across batches when the batch label is available."""
        n = len(X1)
        if n <= cap:
            return X1, X2, md, 0
        lab = (md["batch_label"].astype(str).values
               if "batch_label" in getattr(md, "columns", []) and len(md) == n
               else np.zeros(n))
        idx = _stratified_subsample(lab, cap, seed=cfg["seed"])
        md_out = md.iloc[idx] if len(md) == n else md
        return X1[idx], X2[idx], md_out, n

    for name, meta in runs_lat:
        lab = f"{Path(name).name} [{models.nice_name(meta['model_type'])}]"
        st.subheader(lab)
        try:
            u_r, z_r, md_r = (models.latent_real(meta["path"], cfg["ref"], batch_ids,
                                                 cfg["cap"], cfg["seed"], **fkw)
                              if show != "generated only"
                              else (np.zeros((0, 2)), np.zeros((0, 2)), pd.DataFrame()))
            u_g, z_g, md_g = (models.latent_gen(meta["path"], cfg["ref"], batch_ids,
                                                cfg["cap"], cfg["seed"], gen_mode,
                                                n_draws=cfg["n_draws"], **fkw)
                              if show != "real only"
                              else (np.zeros((0, 2)), np.zeros((0, 2)), pd.DataFrame()))
        except Exception as e:  # noqa: BLE001
            st.warning(f"Skipped **{lab}** — {e}")
            continue
        u_r, z_r, md_r, n_r_full = _cap_side(u_r, z_r, md_r, int(max_pts))
        u_g, z_g, md_g, n_g_full = _cap_side(u_g, z_g, md_g, int(max_pts))
        if n_r_full or n_g_full:
            bits = []
            if n_r_full:
                bits.append(f"{len(u_r):,} of {n_r_full:,} real")
            if n_g_full:
                bits.append(f"{len(u_g):,} of {n_g_full:,} generated")
            st.caption("Subsampled for plotting (stratified across batches): "
                       + " and ".join(bits) + " points shown.")
        # PCA frame = whichever side is present (prefer real); project the other onto it
        anchor = u_r if len(u_r) >= 3 else u_g
        if len(anchor) < 3:
            st.warning("Too few samples for the current selection.")
            continue

        cmap = (None if by_attr
                else {"real": models.REAL_COLOR, "generated": "#d62728"})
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
        elif by_attr:
            cmap = colors.stable_discrete_colors(np.concatenate([r_lab, g_lab]))
        cols = st.columns(2)
        for col, lname, Xr, Xg in [(cols[0], "u", u_r, u_g), (cols[1], "z", z_r, z_g)]:
            cr, cg, suffix = _latent_embed_2d(Xr, Xg, method, cfg["seed"])
            frames = []
            if len(Xr):
                frames.append(pd.DataFrame({"PC1": cr[:, 0], "PC2": cr[:, 1],
                                            "source": "real", "colour": r_lab}))
            if len(Xg):
                frames.append(pd.DataFrame({"PC1": cg[:, 0], "PC2": cg[:, 1],
                                            "source": "generated", "colour": g_lab}))
            plot = pd.concat(frames, ignore_index=True)
            axname = "PC" if method == "PCA" else method
            scat = dict(x="PC1", y="PC2", color="colour", color_discrete_map=cmap,
                        labels={"PC1": f"{axname}1", "PC2": f"{axname}2"},
                        category_orders={"colour": colour_order
                                         or io.grouped_category_order(plot["colour"])},
                        title=f"{lname}   ({suffix})")
            if separate and plot["source"].nunique() > 1:
                # real (top) vs generated (bottom) on the SAME embedding axes
                fig = px.scatter(plot, facet_row="source", **scat)
                fig.update_yaxes(matches="y").update_xaxes(matches="x")
                fig.update_layout(height=680)
            else:
                fig = px.scatter(
                    plot, symbol="source" if by_attr else None,
                    **scat)
            fig.update_traces(marker=dict(size=6, opacity=0.6))
            with col:
                show_plot(fig, width="stretch")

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
                         width="stretch")


def _c2st_stats_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per-model (run) key-stats table from the long C2ST summary rows
    (columns: run, latent, auc, auc_std, accuracy, n_per_group). Pivots the two
    latents (u/z or z/v) into columns — AUC, AUC std and accuracy per latent, plus
    n_per_group — one row per model tested, for at-a-glance comparison."""
    def piv(val, pre):
        return df.pivot(index="run", columns="latent", values=val).add_prefix(pre)
    auc = piv("auc", "AUC_").round(3)
    std = piv("auc_std", "AUCstd_").round(3)
    acc = piv("accuracy", "acc_").round(3)
    n = df.groupby("run")["n_per_group"].first().rename("n_per_group").astype(int)
    return pd.concat([auc, std, acc, n], axis=1)


def _latent_c2st_tab(cfg, runs_lat, batch_ids, fkw, md_all, cat_cols):
    st.caption(
        "Train an MLP to predict a chosen covariate (batch / disease / other) "
        "from the estimated **u** vs **z** latents of REAL samples — a direct "
        "probe of what each latent actually encodes, complementing the PCA tab's "
        "visual version of the same question. **u** is batch-corrected by "
        "construction; **z** = u + the u→z batch residual. So the headline check "
        "is BATCH: AUC on u should sit near chance AND be clearly lower than z's "
        "(the model does encode batch, just not in u). But 'near chance' only "
        "holds when batch and biology are independent in this cohort — where a "
        "study is skewed toward one disease, u is SUPPOSED to keep that "
        "biology, so some batch-predictability from u is inherited real signal, "
        "not leakage. Check the batch↔disease association caption above before "
        "reading the AUC as a leakage verdict. Phenotype columns are metadata "
        "the model never saw — predictable signal there is inherited from the "
        "composition itself, not from conditioning.")

    run_names = [n for n, _ in runs_lat]
    runs_by_name = dict(runs_lat)
    def _c2st_run_label(n: str) -> str:
        dedup = models.dedup_tag(runs_by_name[n])
        return (f"{Path(n).name} [{models.nice_name(runs_by_name[n]['model_type'])}]"
                + (f"  ·  ⚠️ {dedup}" if dedup else ""))

    sel_names = st.multiselect(
        "Runs", run_names, default=run_names[:1], key="latent_c2st_runs",
        format_func=_c2st_run_label,
        help="Pick ≥1 run — with more than one, each run's u/z is tested "
             "separately and a summary table/chart compares AUC across runs.")
    if not sel_names:
        st.info("Pick ≥1 run.")
        return

    disease_col = "disease" if "disease" in md_all.columns else None
    group_cols = list(cat_cols)
    if "batch_label" in md_all.columns:
        group_cols = ["batch_label"] + group_cols
    if not group_cols:
        st.info("No groupable metadata columns for this cohort.")
        return
    gcol = st.selectbox("Covariate to predict", group_cols, key="latent_c2st_gcol")

    # md_r (and therefore group membership) is the same real cohort rows for
    # every run — only the u/z encoding differs by model — so fetch it once
    # from the first selected run, reusing its (u, z) rather than re-encoding.
    try:
        u_r0, z_r0, md_r = models.latent_real(runs_by_name[sel_names[0]]["path"],
                                              cfg["ref"], batch_ids, cfg["cap"],
                                              cfg["seed"], **fkw)
    except Exception as e:  # noqa: BLE001
        st.warning(f"Could not encode real samples — {e}")
        return
    if len(md_r) == 0 or gcol not in md_r.columns:
        st.warning("No real samples for the current selection.")
        return

    groups = _pick_groups(md_r[gcol], "latent_c2st_grp", gcol == disease_col)
    if len(groups) < 2:
        st.info(f"Pick ≥2 {gcol} values/tokens to compare.")
        return
    sizes = {g: int(m.sum()) for g, m in groups.items()}
    st.caption(" · ".join(f"**{g}**: {n} samples" for g, n in sizes.items()))
    if any(n < 10 for n in sizes.values()):
        st.warning("Need ≥10 samples in every selected group for a stable classifier test.")
        return

    source = models.run_source(cfg["ref"])
    arch = mlp_arch_controls(source, "latent_c2st", n_samples=min(sizes.values()),
                             n_features=z_r0.shape[1], n_classes=len(groups))
    c1, c2 = st.columns(2)
    n_folds = c1.slider("CV folds", 2, 10, 5, key="latent_c2st_folds")
    seed = c2.number_input("Seed", 0, 9999, 0, key="latent_c2st_seed")

    if not c2st.available():
        st.error("scikit-learn is required for the classifier test — install it to enable this tab.")
        return
    if st.button("Run classifier test on u and z", key="latent_c2st_run_btn"):
        names = list(groups)
        summary_rows = []
        n_runs = len(sel_names)
        bar = st.progress(0.0, text="Starting…")
        for i, rn in enumerate(sel_names):
            meta = runs_by_name[rn]
            lab = f"{Path(rn).name} [{models.nice_name(meta['model_type'])}]"
            if rn == sel_names[0]:
                u_r, z_r = u_r0, z_r0
            else:
                try:
                    u_r, z_r, _ = models.latent_real(meta["path"], cfg["ref"],
                                                      batch_ids, cfg["cap"],
                                                      cfg["seed"], **fkw)
                except Exception as e:  # noqa: BLE001
                    st.warning(f"Skipped **{lab}** — {e}")
                    continue
            with st.expander(lab, expanded=(n_runs == 1)):
                result_cols = st.columns(2)
                for col, lname, X in [(result_cols[0], "u", u_r),
                                      (result_cols[1], "z", z_r)]:
                    Xg = {g: X[m] for g, m in groups.items()}
                    with col:
                        st.markdown(f"**{lname} latent**")
                        try:
                            res = c2st.run_c2st_multi(
                                Xg, arch, int(seed), int(n_folds),
                                progress_cb=_model_loop_progress(
                                    bar, i, n_runs, lab, f"{lname} latent"))
                        except Exception as e:  # noqa: BLE001
                            st.error(f"Classifier test failed: {e}")
                            continue
                        _rk = f"lat{i}_{lname}"
                        if len(names) == 2:
                            _show_c2st_result(res, names[0], names[1], key=_rk,
                                              term="classifier test")
                        else:
                            _show_c2st_result(res, key=_rk, term="classifier test")
                        summary_rows.append(dict(
                            run=lab, latent=lname, auc=res["auc_mean"],
                            auc_std=res["auc_std"], accuracy=res["acc_mean"],
                            n_per_group=res["n_per_group"]))
        bar.empty()
        if summary_rows:
            df = pd.DataFrame(summary_rows)
            st.subheader(f"Key classifier-test statistics per model — predicting {gcol}")
            tbl = _c2st_stats_table(df)
            st.dataframe(tbl, width="stretch")
            st.download_button("⬇ Download stats (CSV)", tbl.to_csv(),
                               file_name="c2st_uz_stats.csv", key="latent_c2st_dl")
            if len(sel_names) > 1:
                fig = px.bar(df, x="run", y="auc", color="latent", barmode="group",
                            error_y="auc_std",
                            title=f"Classifier-test AUC predicting {gcol} from u vs z")
                fig.add_hline(y=0.5, line_dash="dash", line_color="gray")
                show_plot(fig, width="stretch", key="latent_c2st_bar")


# ── Section: Classifier test (C2ST for real-vs-generated fidelity, or a plain
#    classifier test for real-data group separation / latent covariate probes) ─
def mlp_arch_controls(source: str, key: str, n_samples: int | None = None,
                      n_features: int | None = None, n_classes: int = 2) -> dict:
    """MLP-architecture controls for the C2ST tabs, defaulting per data source
    (cMD: K=130 species, ~18.8k samples; HMC: K~61 genera, noisier 16S counts)
    — see :data:`lib.c2st.DEFAULT_ARCH`. When ``n_samples``/``n_features`` are
    supplied (the current comparison's actual shape), the suggested defaults
    scale to it via :func:`lib.c2st.adaptive_arch` instead of always using the
    source's fixed full-cohort preset — the user can still override any field
    below regardless."""
    d = c2st.adaptive_arch(source, n_samples, n_features, n_classes)
    shape_sig = (
        f"{source}_{n_samples if n_samples is not None else 'na'}_"
        f"{n_features if n_features is not None else 'na'}_{n_classes}_"
        f"{'-'.join(str(h) for h in d['hidden_layer_sizes'])}_{d['alpha']:.6g}"
    )
    balanced_total = ((int(n_samples) * int(n_classes))
                      if n_samples is not None and n_classes is not None else None)
    with st.expander("MLP classifier architecture", expanded=False):
        if balanced_total is not None and n_features is not None:
            st.caption(
                f"Defaults for {balanced_total:,} balanced training rows "
                f"({int(n_samples):,}/class × {int(n_classes)} labels), "
                f"{int(n_features):,} features.")
        c1, c2, c3 = st.columns(3)
        hidden_str = c1.text_input(
            "Hidden layer sizes (comma-sep)",
            ",".join(str(h) for h in d["hidden_layer_sizes"]),
            key=f"{key}_hidden_{shape_sig}",
            help="e.g. '256,128,64' = three hidden layers. Defaults scale with "
                 "the filtered balanced sample count, number of labels, feature "
                 "dimension, and source.")
        acts = ["relu", "tanh", "logistic"]
        activation = c2.selectbox("Activation", acts,
                                  index=acts.index(d["activation"]),
                                  key=f"{key}_activation_{shape_sig}")
        alpha = c3.number_input("L2 (alpha)", 0.0, 1.0, float(d["alpha"]),
                                format="%.5f", key=f"{key}_alpha_{shape_sig}")
        c4, c5, c6 = st.columns(3)
        lr = c4.number_input("Learning rate (init)", 1e-5, 1.0,
                             float(d["learning_rate_init"]), format="%.5f",
                             key=f"{key}_lr_{shape_sig}")
        max_iter = c5.slider("Max iterations", 50, 1000, int(d["max_iter"]), 50,
                             key=f"{key}_maxiter_{shape_sig}")
        early_stop = c6.checkbox("Early stopping", value=bool(d["early_stopping"]),
                                 key=f"{key}_earlystop_{shape_sig}")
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


def _show_c2st_result(res: dict, label_a: str = "real", label_b: str = "generated",
                      key: str = "", term: str = "classifier test"):
    """Render a classifier-test result — a binary comparison (``res`` has
    'fpr'/'tpr') gets the ROC curve; a >2-group comparison gets an
    out-of-fold confusion matrix + per-class one-vs-rest AUC instead (see
    :func:`lib.c2st.run_c2st_multi`).

    ``term`` is the name shown in chart titles — "classifier test" for every
    current caller (:func:`_c2st_real`'s real-data group comparison,
    :func:`_latent_c2st_tab`/:func:`_zb_c2st_tab`'s covariate-from-latent
    probes). "C2ST" is reserved for the literal real-vs-generated fidelity
    check in :func:`_c2st_models`, which renders its own chart directly
    rather than going through this helper — pass ``term="C2ST"`` here only if
    a future caller needs this exact renderer for that specific comparison.

    ``key`` disambiguates this render's chart/table IDs when the caller shows more
    than one result on the same page (e.g. the u vs z latent panels) — required or
    Streamlit raises StreamlitDuplicateElementId."""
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
            title=f"{term} ROC — {label_a} vs {label_b} "
                  "(0.5 = indistinguishable, 1.0 = fully separable)",
            xaxis_title="False positive rate", yaxis_title="True positive rate")
        show_plot(fig, width="stretch", key=f"c2st_roc_{key}")
    else:
        classes = res["classes"]
        conf = res["confusion"]
        norm = conf / np.clip(conf.sum(1, keepdims=True), 1, None)
        fig = go.Figure(go.Heatmap(z=norm, x=classes, y=classes, colorscale="Blues",
                                   zmin=0, zmax=1, text=conf, texttemplate="%{text}"))
        fig.update_layout(
            title=f"{term} out-of-fold confusion matrix (row-normalised; raw counts shown)",
            xaxis_title="predicted", yaxis_title="actual")
        show_plot(fig, width="stretch", key=f"c2st_conf_{key}")
        pc = pd.DataFrame({"group": list(res["per_class_auc"]),
                           "one-vs-rest AUC": list(res["per_class_auc"].values())})
        st.dataframe(pc.set_index("group"), width="stretch",
                     key=f"c2st_pc_{key}")
    st.dataframe(pd.DataFrame({"fold": range(1, len(res["fold_auc"]) + 1),
                               "AUC": res["fold_auc"], "accuracy": res["fold_acc"]}
                              ).set_index("fold"), width="stretch",
                 key=f"c2st_fold_{key}")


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
    count)" (the N largest groups by sample count — e.g. comparing the N
    biggest batches when grouping by batch, without listing them all).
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

    if len(opts) < 2:
        st.info(f"Need at least 2 {label}s; found {len(opts)}.")
        return {}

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
    keep = filter_controls(ds, props, meta, "c2st", source=source)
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
        st.warning("Need ≥10 samples in every selected group for a stable classifier test.")
        return

    arch = mlp_arch_controls(source, "c2st_real", n_samples=min(sizes.values()),
                             n_features=props.shape[1], n_classes=len(groups))
    c1, c2, c3 = st.columns(3)
    n_folds = c1.slider("CV folds", 2, 10, 5, key="c2st_real_folds")
    seed = c2.number_input("Seed", 0, 9999, 0, key="c2st_real_seed")
    mode = c3.radio("Across groups", ["Joint (one classifier)", "Pairwise (matrix)"],
                    key="c2st_real_mode",
                    help="Joint = one multi-class classifier over ALL selected groups "
                         "(macro AUC + confusion). Pairwise = a separate binary "
                         "classifier for every PAIR → an AUC matrix, so you can compare "
                         "many batches/choices at once and see which are distinguishable "
                         "from which.")

    if not c2st.available():
        st.error("scikit-learn is required for the classifier test — install it to enable this tab.")
        return
    if st.button("Run classifier test", key="c2st_real_run"):
        X = diversity.clr(props.values)
        Xg = {g: X[m] for g, m in groups.items()}
        names = list(groups)
        bar = st.progress(0.0, text="Starting…")
        if mode.startswith("Pairwise"):
            try:
                res = c2st.run_c2st_pairwise(Xg, arch, int(seed), int(n_folds),
                                             progress_cb=_fold_progress_cb(bar, "pairs"))
            except Exception as e:  # noqa: BLE001
                bar.empty(); st.error(f"Classifier test failed: {e}"); return
            bar.empty()
            _show_c2st_pairwise(res, gcol)
            A = np.asarray(res["auc"]); iu = np.triu_indices(len(A), 1)
            history.record("c2st", dict(
                test="real: pairwise group AUC matrix", source=source, group_col=gcol,
                groups=", ".join(names), auc_mean=round(float(np.nanmean(A[iu])), 4),
                auc_max=round(float(np.nanmax(A[iu])), 4),
                folds=int(n_folds), seed=int(seed)))
            return
        try:
            res = c2st.run_c2st_multi(Xg, arch, int(seed), int(n_folds),
                                      progress_cb=_fold_progress_cb(bar))
        except Exception as e:  # noqa: BLE001
            bar.empty()
            st.error(f"Classifier test failed: {e}")
            return
        bar.empty()
        if len(names) == 2:
            _show_c2st_result(res, names[0], names[1], key="real", term="classifier test")
        else:
            _show_c2st_result(res, key="real", term="classifier test")
        history.record("c2st", dict(
            test="real: group separation", source=source, group_col=gcol,
            groups=", ".join(names), auc=round(res["auc_mean"], 4),
            auc_std=round(res["auc_std"], 4), accuracy=round(res["acc_mean"], 4),
            n_per_group=res["n_per_group"], folds=int(n_folds), seed=int(seed)))


def _show_c2st_pairwise(res: dict, gcol: str):
    """Render a pairwise classifier-test AUC matrix (heatmap + table). AUC→0.5
    = the pair is indistinguishable; →1.0 = easily separable."""
    names = res["names"]
    df = pd.DataFrame(res["auc"], index=names, columns=names)
    st.markdown(f"**Pairwise classifier-test AUC by {gcol}** (0.5 = indistinguishable, "
                "1.0 = separable). Each cell is a binary classifier trained on that pair.")
    fig = px.imshow(df, text_auto=".2f", color_continuous_scale="Reds",
                    zmin=0.5, zmax=1.0, aspect="auto",
                    title="Pairwise classifier-test AUC (CLR)")
    show_plot(fig, width="stretch")
    st.dataframe(df.style.format("{:.3f}"), width="stretch")


def _c2st_models():
    st.caption(
        "Generate batch-conditional samples and run an MLP classifier against real — "
        "classic C2ST fidelity check (AUC → 0.5 = the model fools the classifier). Or "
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
    # filter state itself now has its own GLOBAL (per-source) preset, saved
    # inside model_filter_spec — this one only covers this page's own
    # batch-selection controls.
    preset_controls(models.run_source(cfg["ref"]), "c2st_models", [
        "c2st_sortby", "c2st_topn", "c2st_top_batch_min_n", "c2st_cap",
        "c2st_seed", "c2st_genmode", "c2st_ndraws"])

    source = models.run_source(cfg["ref"])
    # exact group sizes aren't known yet (generation hasn't happened) -- cap
    # is the best available upper-bound proxy for this heuristic's purposes.
    arch = mlp_arch_controls(source, "c2st_models", n_samples=cfg["cap"],
                             n_features=models.run_K(cfg["ref"]))
    n_folds = st.slider("CV folds", 2, 10, 5, key="c2st_models_folds")

    if not c2st.available():
        st.error("scikit-learn is required — install it to enable this tab.")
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
    st.caption(
        f"Current data after extra filters: {len(real_c):,} real samples; each "
        f"selected model will generate up to {len(real_c) * cfg['n_draws']:,} "
        "matched samples.")
    if cfg["n_draws"] > 1:
        # c2st.run_c2st_multi balances every group down to the smallest one, so
        # a bigger generated side is thinned back to the real count before the
        # classifier ever sees it -- it varies WHICH generated rows are used,
        # not how many.
        st.caption(
            f"ℹ️ The classifier balances groups to the smallest, so the extra "
            f"{cfg['n_draws']}x draws are thinned back to {len(real_c):,} per "
            "group — they change which generated rows are tested, not the test's "
            "power. Raise **Cap / batch** for a genuinely larger comparison.")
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
                                              cfg["cap"], cfg["seed"],
                                              mode=cfg["gen_mode"],
                                              n_draws=cfg["n_draws"], **fkw)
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
                history.record("c2st", dict(
                    test="real vs generated (fidelity)", ref=Path(cfg["ref"]).name,
                    model=f"{name} [{models.nice_name(meta['model_type'])}]",
                    auc=round(res["auc_mean"], 4), auc_std=round(res["auc_std"], 4),
                    n_per_group=res["n_per_group"], cap=cfg["cap"],
                    folds=int(n_folds), seed=cfg["seed"],
                    gen_mode=cfg["gen_mode"], n_draws=cfg["n_draws"]))
            bar.empty()
            if not rows:
                st.warning("No models produced a result.")
                return
            df = pd.DataFrame(rows).set_index("model")
            st.dataframe(df.style.format({"auc": "{:.3f}", "auc_std": "{:.3f}",
                                          "accuracy": "{:.3f}"}),
                        width="stretch")
            fig = px.bar(df.reset_index(), x="model", y="auc", error_y="auc_std",
                        title="Real-vs-generated C2ST AUC (→0.5 = indistinguishable)")
            fig.add_hline(y=0.5, line_dash="dash", line_color="gray")
            show_plot(fig, width="stretch")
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

        if st.button("Run group-separation classifier test for every model",
                     key="c2st_models_group_run"):
            Xg_real = {g: real_X[m] for g, m in groups.items()}
            bar = st.progress(0.0, text="Real data…")
            try:
                res_real = c2st.run_c2st_multi(
                    Xg_real, arch, cfg["seed"], int(n_folds),
                    progress_cb=_fold_progress_cb(bar, "Real data"))
            except Exception as e:  # noqa: BLE001
                bar.empty()
                st.error(f"Real classifier test failed: {e}")
                return
            rows = [dict(dataset="real", auc=res_real["auc_mean"],
                        auc_std=res_real["auc_std"],
                        n_per_group=res_real["n_per_group"])]
            n_models = len(cfg["runs"])
            for i, (name, meta) in enumerate(cfg["runs"]):
                cb = _model_loop_progress(bar, i, n_models, name, "generating…")
                try:
                    gen_c = models.gen_pooled(meta["path"], cfg["ref"], batch_ids,
                                              cfg["cap"], cfg["seed"],
                                              mode=cfg["gen_mode"],
                                              n_draws=cfg["n_draws"], **fkw)
                    if len(gen_c) != len(real_c) * cfg["n_draws"]:
                        raise ValueError(
                            "generated/real row counts don't match — rerun with "
                            "the same batches/cap/filters.")
                    gen_X = diversity.clr(models.counts_to_props(gen_c))
                    # gen_pooled returns its rows replicate-major, i.e. n_draws
                    # stacked copies of the real ordering, so a real-row group
                    # mask tiles onto the generated rows unchanged.
                    Xg_gen = {g: gen_X[np.tile(m, cfg["n_draws"])]
                              for g, m in groups.items()}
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
                        width="stretch")
            fig = px.bar(df.reset_index(), x="dataset", y="auc", error_y="auc_std",
                        title=f"Group-separation classifier-test AUC by {gcol} "
                              "(real vs each model's generated)")
            fig.add_hline(y=0.5, line_dash="dash", line_color="gray")
            show_plot(fig, width="stretch")


def page_c2st():
    st.header("Classifier test")
    st.caption(
        "Train an MLP to distinguish two OR MORE groups of CLR-transformed "
        "samples — AUC near 0.5 means indistinguishable, near 1.0 means easily "
        "separable (with >2 groups, AUC is the macro one-vs-rest average and "
        "you also get a confusion matrix). Use it either as a real-data "
        "signal-detection probe (can a classifier pick up disease/batch/other "
        "structure?) or, specifically comparing real vs generated, as a "
        "fidelity check on trained models (C2ST proper).")
    tab_real, tab_models = ((st.container(), None) if MODEL_FREE else
                            st.tabs(["Real data (by group)", "Real vs models"]))
    with tab_real:
        _c2st_real()
    if tab_models is not None:
        with tab_models:
            _c2st_models()
    history.render("c2st", "Classifier-test run history")


# ── Section: MMD² (maximum mean discrepancy) ──────────────────────────────────
def _mmd_controls(prefix: str):
    """Shared cap / permutation / seed controls for the MMD tabs."""
    c1, c2, c3 = st.columns(3)
    cap = c1.slider("Max samples/group", 50, 800, 400, 50, key=f"{prefix}_cap",
                    help="Each group is subsampled to this size before the O(n·m) "
                         "kernel (keeps memory/time bounded).")
    n_perm = c2.slider("Permutations", 0, 1000, 200, 50, key=f"{prefix}_perm",
                       help="Label-permutation null for the p-value (0 = skip, "
                            "MMD² only).")
    seed = c3.number_input("Seed", 0, 9999, 0, key=f"{prefix}_seed")
    return int(cap), int(n_perm), int(seed)


def _compare_group_picker(key: str):
    """Shared 'Distribution comparison' controls: dataset + filters + a
    grouping column -> >=2 mutually-exclusive groups. Reused by every
    Distribution-comparison sub-tab (MMD², RDR, Alpha, Beta) so the picker
    only appears once and every measure compares the SAME groups — different
    metadata cuts of a cohort, or an uploaded cohort against real data (an
    upload's ``UPLOAD_SET_COL`` is just another groupable column).

    Returns ``(source, ds, props, meta, groups)`` or ``None`` if fewer than 2
    groups are picked yet."""
    source, opts, ds = dataset_controls(key)
    props, meta = ds["props"], ds["meta"]
    keep = filter_controls(ds, props, meta, key, source=source)
    if not keep.all():
        props, meta = props[keep], meta[keep]
    if len(props) == 0:
        st.warning("No samples for the current filter selection.")
        return None

    disease_col = ds.get("disease_col")
    group_cols = list(ds["cat_cols"])
    if ds["batch_col"] not in group_cols:
        group_cols = [ds["batch_col"]] + group_cols
    default_gcol = UPLOAD_SET_COL if UPLOAD_SET_COL in group_cols else ds["batch_col"]
    gcol = st.selectbox(
        "Grouping column (disease / batch / uploaded cohort / other)",
        group_cols, index=group_cols.index(default_gcol), key=f"{key}_gcol")
    groups = _pick_groups(meta[gcol], f"{key}_grp", gcol == disease_col)
    if len(groups) < 2:
        st.info(f"Pick ≥2 {gcol} values/tokens to compare.")
        return None
    return source, ds, props, meta, groups


def _mmd_compare(source: str, groups: dict[str, np.ndarray], props: pd.DataFrame):
    sizes = {g: int(m.sum()) for g, m in groups.items()}
    st.caption(" · ".join(f"**{g}**: {n} samples" for g, n in sizes.items()))
    if any(n < 10 for n in sizes.values()):
        st.warning("Need ≥10 samples in every selected group for a stable MMD².")
        return

    cap, n_perm, seed = _mmd_controls("cmp_mmd")
    if not st.button("Compute pairwise MMD²", key="cmp_mmd_run"):
        return
    X = diversity.clr(props.values)
    Xg = {g: X[m] for g, m in groups.items()}
    bar = st.progress(0.0, text="Starting…")
    try:
        res = mmd.mmd2_pairwise(Xg, n_perm, seed, cap,
                                progress_cb=_fold_progress_cb(bar, "pairs"))
    except Exception as e:  # noqa: BLE001
        bar.empty()
        st.error(f"MMD² failed: {e}")
        return
    bar.empty()
    _show_mmd_matrix(res, n_perm)
    M = np.asarray(res["mmd2"]); iu = np.triu_indices(len(M), 1)
    history.record("mmd", dict(
        test="compare: pairwise group distance", source=source,
        groups=", ".join(res["names"]),
        mmd2_mean=round(float(M[iu].mean()), 5), mmd2_max=round(float(M[iu].max()), 5),
        n_perm=int(n_perm), cap=int(cap), seed=int(seed)))


def _show_mmd_matrix(res: dict, n_perm: int):
    """Render a pairwise-MMD² result: a distance heatmap (+ p-value heatmap when
    a permutation null was run). Lower MMD² = closer distributions."""
    names = res["names"]
    dfm = pd.DataFrame(res["mmd2"], index=names, columns=names)
    st.markdown("**MMD² (lower = closer distributions; 0 = identical)**")
    fig = px.imshow(dfm, text_auto=".3f", color_continuous_scale="Blues",
                    aspect="auto", title="Pairwise RBF MMD² (CLR)")
    show_plot(fig, width="stretch")
    st.dataframe(dfm.style.format("{:.4f}"), width="stretch")
    if n_perm > 0:
        dfp = pd.DataFrame(res["p_value"], index=names, columns=names)
        st.markdown(f"**Permutation p-values** ({n_perm} shuffles; H₀: same "
                    "distribution — small p ⇒ significantly different)")
        figp = px.imshow(dfp, text_auto=".3f", color_continuous_scale="Reds_r",
                         zmin=0, zmax=1, aspect="auto", title="MMD² permutation p-value")
        show_plot(figp, width="stretch")


def _mmd_models():
    st.caption(
        "Generate batch-conditional samples and measure the RBF MMD² between each "
        "model's generated cohort and the matched real cohort — the same "
        "distribution-fidelity metric as the offline `evaluate_suite` and the "
        "project writeup's Table 3 (lower = closer to real; permutation p→1 means "
        "indistinguishable). CLR-transformed, median-heuristic bandwidth.")
    cfg = model_comparison_controls("mmd")
    if not cfg:
        return
    batch_ids = tuple(b for b, _, _ in
                      models.top_batches(cfg["ref"], cfg["top_n"], cfg["sort_by"],
                                         cfg["batch_min_n"]))
    fkw = model_filter_spec(cfg["ref"], "mmd", batch_ids)
    preset_controls(models.run_source(cfg["ref"]), "mmd_models", [
        "mmd_sortby", "mmd_topn", "mmd_top_batch_min_n", "mmd_cap",
        "mmd_seed", "mmd_genmode", "mmd_ndraws"])

    # cap/seed come from model_comparison_controls (they size the pooled real/gen
    # cohorts); the kernel then uses that same cap, so only the permutation count
    # is MMD-specific here.
    cap, seed = cfg["cap"], cfg["seed"]
    n_perm = st.slider("Permutations", 0, 1000, 200, 50, key="mmd_models_perm",
                       help="Label-permutation null for the p-value (0 = skip).")
    try:
        real_c, _, _ = models.real_pooled(cfg["ref"], batch_ids, cfg["cap"],
                                          cfg["seed"], **fkw)
    except Exception as e:  # noqa: BLE001
        st.error(f"Sampling real cohort failed: {e}")
        return
    if len(real_c) < 10:
        st.warning("Too few real samples for the current selection.")
        return
    st.caption(
        f"Current data after extra filters: {len(real_c):,} real samples; "
        f"each selected model generates up to {len(real_c) * cfg['n_draws']:,} "
        f"matched samples (then both sides are capped at {cap:,}/group for the "
        "kernel).")
    if cfg["n_draws"] > 1 and len(real_c) >= cap:
        st.caption(
            f"⚠️ The real side is already at the {cap:,}/group kernel cap, so the "
            f"extra {cfg['n_draws']}x generated draws are subsampled straight "
            "back down to it — they change which rows the kernel sees, not how "
            "many. Raise **Cap / batch** if you want the denser cloud to count.")
    real_X = diversity.clr(models.counts_to_props(real_c))

    if st.button("Compute real-vs-generated MMD² for every model",
                 key="mmd_models_run"):
        rows = []
        n_models = len(cfg["runs"])
        bar = st.progress(0.0, text="Starting…")
        for i, (name, meta) in enumerate(cfg["runs"]):
            bar.progress(i / max(n_models, 1), text=f"{name}: generating…")
            try:
                gen_c = models.gen_pooled(meta["path"], cfg["ref"], batch_ids,
                                          cfg["cap"], cfg["seed"],
                                          mode=cfg["gen_mode"],
                                          n_draws=cfg["n_draws"], **fkw)
                gen_X = diversity.clr(models.counts_to_props(gen_c))
                res = mmd.mmd2_test(real_X, gen_X, n_perm, seed, cap)
            except Exception as e:  # noqa: BLE001
                st.warning(f"Skipped **{name}** — {e}")
                continue
            rows.append(dict(
                model=f"{name} [{models.nice_name(meta['model_type'])}]",
                mmd2=res["mmd2"], p_value=res["p_value"],
                null_mean=res["null_mean"]))
            history.record("mmd", dict(
                test="real vs generated (fidelity)", ref=Path(cfg["ref"]).name,
                model=f"{name} [{models.nice_name(meta['model_type'])}]",
                mmd2=round(res["mmd2"], 5), p_value=round(res["p_value"], 4),
                null_mean=round(res["null_mean"], 5), cap=int(cap),
                n_perm=int(n_perm), seed=cfg["seed"],
                gen_mode=cfg["gen_mode"], n_draws=cfg["n_draws"]))
        bar.empty()
        if not rows:
            st.warning("No models produced a result.")
            return
        df = pd.DataFrame(rows).sort_values("mmd2").set_index("model")
        st.dataframe(df.style.format({"mmd2": "{:.4f}", "p_value": "{:.3f}",
                                      "null_mean": "{:.4f}"}),
                     width="stretch")
        fig = px.bar(df.reset_index(), x="model", y="mmd2",
                     title="Real-vs-generated MMD² (lower = closer to real)")
        show_plot(fig, width="stretch")


# ── Section: RDR (relative density ratio) ──────────────────────────────────────
def rdr_arch_controls(key: str, n_features: int | None = None,
                      n_samples: int | None = None) -> dict:
    """Torch ratio-net architecture controls for the RDR page, prefilled with
    :func:`lib.rdr.adaptive_arch` (scaled to the CLR feature dimension and the
    pooled real+generated sample count). Every field is overridable."""
    d = rdr.adaptive_arch(n_features, n_samples)
    sig = (f"{n_features}_{n_samples}_"
           f"{'-'.join(str(h) for h in d['hidden'])}_{d['epochs']}")
    with st.expander("Ratio-net (MLP) architecture", expanded=False):
        if n_features is not None and n_samples is not None:
            st.caption(
                f"Defaults for {int(n_samples):,} pooled real+generated rows, "
                f"{int(n_features):,} CLR features — width tracks the feature "
                "dimension, depth the sample count.")
        c1, c2, c3 = st.columns(3)
        hidden_str = c1.text_input(
            "Hidden layer sizes (comma-sep)",
            ",".join(str(h) for h in d["hidden"]), key=f"{key}_hidden_{sig}",
            help="e.g. '128,128,128' = three ReLU hidden layers before the "
                 "bounded-sigmoid r∈(0,2) head.")
        epochs = c2.slider("Epochs (full-batch Adam)", 50, 1500, int(d["epochs"]),
                           50, key=f"{key}_epochs_{sig}")
        alpha_head = c3.number_input(
            "Head temperature α", 0.05, 2.0, float(d["alpha_head"]), 0.05,
            key=f"{key}_alpha_{sig}",
            help="r = 2·σ(α·h); smaller α keeps the ratio gentler / more stable "
                 "on higher-dimensional inputs (the paper uses 0.1 for 614-dim).")
        c4, c5 = st.columns(2)
        lr = c4.number_input("Learning rate", 1e-5, 1.0, float(d["lr"]),
                             format="%.5f", key=f"{key}_lr_{sig}")
        wd = c5.number_input("Weight decay (L2)", 0.0, 1.0, float(d["weight_decay"]),
                             format="%.5f", key=f"{key}_wd_{sig}")
    try:
        hidden = tuple(int(x.strip()) for x in hidden_str.split(",") if x.strip())
    except ValueError:
        hidden = None
    if not hidden:
        st.warning("Couldn't parse hidden layer sizes — using the default.")
        hidden = d["hidden"]
    return dict(hidden=hidden, epochs=int(epochs), alpha_head=float(alpha_head),
                lr=float(lr), weight_decay=float(wd))


def _rdr_histogram(res: dict, nbins: int, key: str):
    """Overlaid histogram of r(x) on real vs generated points, with the r=1
    (perfect-fit) reference line."""
    r_real, r_gen = res["r_real"], res["r_gen"]
    df = pd.concat([
        pd.DataFrame({"r": r_real, "points": "real (∼p)"}),
        pd.DataFrame({"r": r_gen, "points": "generated (∼q)"}),
    ], ignore_index=True)
    fig = px.histogram(
        df, x="r", color="points", nbins=int(nbins), barmode="overlay",
        histnorm="probability density", range_x=[0, 2],
        color_discrete_map={"real (∼p)": models.REAL_COLOR,
                            "generated (∼q)": "#d62728"},
        title="RDR r(x) — mass at 1 = well-matched; real mass →2 = under-covered, "
              "generated mass →0 = hallucinated")
    fig.update_traces(opacity=0.6)
    fig.add_vline(x=1.0, line_dash="dash", line_color="gray")
    fig.update_layout(xaxis_title="r(x) = 2p/(p+q)", legend_title_text="")
    show_plot(fig, width="stretch", key=f"rdr_hist_{key}")


def _rdr_per_batch(per_batch: pd.DataFrame, key: str):
    """Per-batch H²(p,m) bar — which studies the generator fits worst."""
    df = per_batch.dropna(subset=["hellinger2"])
    if df.empty:
        return
    fig = px.bar(df, x="batch", y="hellinger2",
                 title="Per-batch Hellinger H²(p, m) (higher = worse fit)")
    fig.add_hline(y=rdr.MAX_HELLINGER2, line_dash="dot", line_color="gray",
                  annotation_text="max (disjoint) ≈ 0.293")
    fig.update_layout(xaxis_title="", yaxis_title="H²(p, m)")
    show_plot(fig, width="stretch", key=f"rdr_batch_{key}")


def _rdr_compare(source: str, groups: dict[str, np.ndarray], props: pd.DataFrame,
                 meta: pd.DataFrame, ds: dict):
    """RDR between exactly two of the picked groups. Unlike MMD² (pairwise over
    all groups at once), each RDR run trains its own ratio-net, so with >2
    groups picked the user chooses which pair to run rather than paying for
    every pair automatically."""
    st.caption(
        "Distributional distance via the **relative density ratio** "
        "r(x) = 2·p(x)/(p(x)+q(x)) ∈ [0,2] between two groups (Xu, Wei & Ma, "
        "arXiv 2510.25507). A small ratio-net MLP is trained on CLR-transformed "
        "samples to estimate r; **r≈1 everywhere ⇒ p≈q**. The global summary is "
        "the squared Hellinger distance **H²(p, m)** between p and the 50/50 "
        "mixture m=(p+q)/2 (0 = perfect, max ≈ 0.293).")
    if not rdr.available():
        st.error("PyTorch is required for RDR.")
        return
    names = list(groups)
    if len(names) > 2:
        c1, c2 = st.columns(2)
        a = c1.selectbox("Group A (∼p)", names, index=0, key="cmp_rdr_a")
        b = c2.selectbox("Group B (∼q)", [n for n in names if n != a],
                         key="cmp_rdr_b")
    else:
        a, b = names[0], names[1]
    ma, mb = groups[a], groups[b]
    if int(ma.sum()) < 20 or int(mb.sum()) < 20:
        st.warning("Need ≥20 samples in each of the two selected groups.")
        return
    X = diversity.clr(props.values)
    Xa, Xb = X[ma], X[mb]
    batch_vals = meta[ds["batch_col"]].astype(str).values
    lab_a, lab_b = batch_vals[ma], batch_vals[mb]
    st.caption(f"**{a}**: {len(Xa):,} samples · **{b}**: {len(Xb):,} samples "
              f"(batch-weighted by `{ds['batch_col']}`).")

    arch = rdr_arch_controls("cmp_rdr", n_features=Xa.shape[1],
                             n_samples=len(Xa) + len(Xb))
    c1, c2, c3 = st.columns(3)
    weighting = c1.selectbox(
        "Batch weighting (final aggregate)", list(rdr.WEIGHTINGS), key="cmp_rdr_weight")
    n_folds = c2.slider("Cross-fit folds", 2, 5, 3, key="cmp_rdr_folds")
    nbins = c3.slider("Histogram bins", 20, 100, 50, key="cmp_rdr_bins")

    if not st.button(f"Estimate RDR: {a} vs {b}", key="cmp_rdr_run"):
        return
    bar = st.progress(0.0, text="Starting…")
    try:
        res = rdr.run_rdr(Xa, Xb, lab_a, lab_b, arch, 0, int(n_folds),
                          progress_cb=_model_loop_progress(bar, 0, 1, f"{a} vs {b}",
                                                           "cross-fit"))
    except Exception as e:  # noqa: BLE001
        bar.empty()
        st.error(f"RDR failed: {e}")
        return
    bar.empty()
    agg = rdr.weighted_aggregate(res["per_batch"], weighting)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Global H²(p, m)", f"{res['global_hellinger2']:.4f}",
              help=f"pooled; 0 = perfect, max ≈ {rdr.MAX_HELLINGER2:.3f}")
    m2.metric(f"Final H² ({weighting.split()[0].lower()})",
              f"{agg['final_hellinger2']:.4f}")
    m3.metric(f"Mean r on {a} (→1 best)", f"{res['pooled_mean_r']:.3f}")
    m4.metric("Mean |r−1| (→0 best)", f"{agg['final_mean_abs_dev']:.3f}")
    _rdr_histogram(res, nbins, key="cmp")
    _rdr_per_batch(res["per_batch"], key="cmp")
    with st.expander("Per-batch RDR table"):
        st.dataframe(res["per_batch"].style.format(
            {"mean_r": "{:.3f}", "mean_abs_dev": "{:.3f}", "hellinger2": "{:.4f}"}),
            width="stretch", key="cmp_rdr_tbl")
    history.record("rdr", dict(
        test="compare: pairwise group density ratio", source=source,
        group_a=a, group_b=b, weighting=weighting,
        global_hellinger2=round(res["global_hellinger2"], 5),
        final_hellinger2=round(agg["final_hellinger2"], 5),
        final_mean_abs_dev=round(agg["final_mean_abs_dev"], 4),
        n_folds=int(n_folds), seed=0))


def _alpha_compare(groups: dict[str, np.ndarray], props: pd.DataFrame):
    alpha = diversity.alpha_diversity(props.values)
    metric = st.selectbox("Metric", ALPHA_METRICS, key="cmp_alpha_metric")
    Xg = {g: alpha[metric].values[m] for g, m in groups.items()}
    sizes = {g: len(v) for g, v in Xg.items()}
    st.caption(" · ".join(f"**{g}**: {n} samples" for g, n in sizes.items()))

    fig = go.Figure()
    for g, vals in Xg.items():
        fig.add_trace(go.Histogram(x=vals, name=g, histnorm="probability density",
                                   opacity=0.55, nbinsx=40))
    fig.update_layout(barmode="overlay", title=f"{metric} by group",
                      xaxis_title=metric, yaxis_title="density")
    show_plot(fig, width="stretch", key="cmp_alpha_hist")

    rows = [dict(group=g, mean=float(np.mean(v)), std=float(np.std(v)), n=len(v))
           for g, v in Xg.items()]
    st.dataframe(pd.DataFrame(rows).set_index("group").style.format(
        {"mean": "{:.4f}", "std": "{:.4f}"}), width="stretch")

    if not st.button("Compute pairwise KS test", key="cmp_alpha_run"):
        return
    try:
        res = diversity.ks_pairwise(Xg)
    except Exception as e:  # noqa: BLE001
        st.error(f"KS test failed: {e}")
        return
    names = res["names"]
    dfk = pd.DataFrame(res["ks"], index=names, columns=names)
    st.markdown("**KS statistic** (higher = more different; 0 = identical)")
    figk = px.imshow(dfk, text_auto=".3f", color_continuous_scale="Blues",
                     aspect="auto", title=f"Pairwise KS statistic ({metric})")
    show_plot(figk, width="stretch", key="cmp_alpha_ks_fig")
    dfp = pd.DataFrame(res["p_value"], index=names, columns=names)
    st.markdown("**KS p-value** (H₀: same distribution — small p ⇒ "
               "significantly different)")
    figp = px.imshow(dfp, text_auto=".3f", color_continuous_scale="Reds_r",
                     zmin=0, zmax=1, aspect="auto", title="KS test p-value")
    show_plot(figp, width="stretch", key="cmp_alpha_p_fig")


def _beta_compare(groups: dict[str, np.ndarray], props: pd.DataFrame):
    metric = st.selectbox("Distance", list(diversity.DISTANCES), key="cmp_beta_metric")
    cap = st.slider("Max samples (O(N²) distance)", 100, 2500, 800, 100,
                    key="cmp_beta_cap")

    union = np.zeros(len(props), dtype=bool)
    lab = np.full(len(props), "", dtype=object)
    for g, m in groups.items():
        union |= m
        lab[m] = g
    idx = np.flatnonzero(union)
    if len(idx) > cap:
        idx = idx[_stratified_subsample(lab[idx], cap, seed=0)]
    sub_props = props.values[idx]
    sub_groups = {g: (lab[idx] == g) for g in groups}
    sizes = {g: int(m.sum()) for g, m in sub_groups.items()}
    st.caption(" · ".join(f"**{g}**: {n} samples" for g, n in sizes.items())
              + f" ({len(idx):,} total after cap)")
    if any(n < 3 for n in sizes.values()):
        st.warning("Need ≥3 samples in every selected group.")
        return

    if not st.button("Compute distance summary", key="cmp_beta_run"):
        return
    try:
        df = diversity.group_distance_summary(sub_props, sub_groups, metric)
    except Exception as e:  # noqa: BLE001
        st.error(f"Distance summary failed: {e}")
        return
    value_cols = [c for c in df.columns if c not in ("group A", "group B")]
    st.dataframe(df.set_index(["group A", "group B"]).style.format(
        {c: "{:.4f}" for c in value_cols}), width="stretch")
    fig = px.bar(df.assign(pair=[f"{a} vs {b}" for a, b in
                                 zip(df["group A"], df["group B"])]),
                x="pair", y="gap vs avg-within (↓)",
                title=f"Between-group gap vs within-group spread ({metric})")
    show_plot(fig, width="stretch", key="cmp_beta_gap_fig")


def _rdr_models():
    st.caption(
        "Distributional model-quality via the **relative density ratio** "
        "r(x) = 2·p(x)/(p(x)+q(x)) ∈ [0,2] of real (p) vs generated (q) "
        "(Xu, Wei & Ma, arXiv 2510.25507). A small ratio-net MLP is trained on "
        "CLR-transformed samples to estimate r; **r≈1 everywhere ⇒ p≈q**. "
        "Per sample, **r→2** = a real region the generator UNDER-covers, **r→0** "
        "= a region it OVER-produces (hallucinated). The global summary is the "
        "squared Hellinger distance **H²(p, m)** between p and the 50/50 mixture "
        "m=(p+q)/2 (0 = perfect, max ≈ 0.293).")
    if not rdr.available():
        st.error("PyTorch is required for RDR.")
        return
    cfg = model_comparison_controls("rdr")
    if not cfg:
        return
    batch_ids = tuple(b for b, _, _ in
                      models.top_batches(cfg["ref"], cfg["top_n"], cfg["sort_by"],
                                         cfg["batch_min_n"]))
    fkw = model_filter_spec(cfg["ref"], "rdr", batch_ids)
    source = models.run_source(cfg["ref"])
    try:
        real_c, real_lab, _ = models.real_pooled(cfg["ref"], batch_ids, cfg["cap"],
                                                 cfg["seed"], **fkw)
    except Exception as e:  # noqa: BLE001
        st.error(f"Sampling real cohort failed: {e}")
        return
    if len(real_c) < 20:
        st.warning("Too few real samples for the current selection (need ≥20).")
        return
    real_X = diversity.clr(models.counts_to_props(real_c))
    st.caption(
        f"Real cohort after filters: {len(real_c):,} samples across "
        f"{len(pd.unique(real_lab)):,} batches; each model generates a matched "
        f"per-batch cohort. r(x) is cross-fit out-of-sample.")
    if cfg["n_draws"] > 1:
        # H^2 is defined against the 50/50 mixture m=(p+q)/2, and rdr.run_rdr
        # realises m as the UNWEIGHTED pool of real + generated rows. More draws
        # per real sample therefore tilts m toward q -- the estimator still runs,
        # but it is no longer the same functional the scoreboard reports.
        st.warning(
            f"**{cfg['n_draws']} draws / real sample** makes the pooled mixture "
            f"(p + {cfg['n_draws']}·q)/{cfg['n_draws'] + 1}, not the 50/50 "
            "m = (p+q)/2 that H² is defined against — these numbers are NOT "
            "comparable with the scoreboard or with anything in CLAUDE.md. "
            "Keep draws at 1 for a reportable H².")

    arch = rdr_arch_controls("rdr", n_features=real_X.shape[1],
                             n_samples=2 * len(real_c))
    c1, c2, c3 = st.columns(3)
    weighting = c1.selectbox(
        "Batch weighting (final aggregate)", list(rdr.WEIGHTINGS), key="rdr_weight",
        help="How per-batch RDR / Hellinger combine into the headline number. "
             "Per-sample = big studies dominate (= pooled); Equal per batch = "
             "macro-average; Inverse = up-weight small studies. The pooled global "
             "H² is reported alongside and is weighting-independent.")
    n_folds = c2.slider("Cross-fit folds", 2, 5, 3, key="rdr_folds")
    nbins = c3.slider("Histogram bins", 20, 100, 50, key="rdr_bins")

    if not st.button("Estimate RDR for every model", key="rdr_run"):
        return
    summary = []
    n_models = len(cfg["runs"])
    bar = st.progress(0.0, text="Starting…")
    for i, (name, meta) in enumerate(cfg["runs"]):
        lab = f"{name} [{models.nice_name(meta['model_type'])}]"
        bar.progress(i / max(n_models, 1), text=f"{name}: generating…")
        try:
            gen_c = models.gen_pooled(meta["path"], cfg["ref"], batch_ids,
                                      cfg["cap"], cfg["seed"],
                                      mode=cfg["gen_mode"],
                                      n_draws=cfg["n_draws"], **fkw)
            gen_lab = models.gen_batch_labels(cfg["ref"], batch_ids, cfg["cap"],
                                              cfg["seed"], n_draws=cfg["n_draws"],
                                              **fkw)
            gen_X = diversity.clr(models.counts_to_props(gen_c))
            res = rdr.run_rdr(real_X, gen_X, real_lab, gen_lab, arch, cfg["seed"],
                              int(n_folds),
                              progress_cb=_model_loop_progress(bar, i, n_models,
                                                               lab, "cross-fit"))
        except Exception as e:  # noqa: BLE001
            st.warning(f"Skipped **{lab}** — {e}")
            continue
        agg = rdr.weighted_aggregate(res["per_batch"], weighting)
        st.subheader(lab)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Global H²(p, m)", f"{res['global_hellinger2']:.4f}",
                  help=f"pooled; 0 = perfect, max ≈ {rdr.MAX_HELLINGER2:.3f}")
        m2.metric(f"Final H² ({weighting.split()[0].lower()})",
                  f"{agg['final_hellinger2']:.4f}")
        m3.metric("Mean r on real (→1 best)", f"{res['pooled_mean_r']:.3f}")
        m4.metric("Mean |r−1| (→0 best)", f"{agg['final_mean_abs_dev']:.3f}")
        _rdr_histogram(res, nbins, key=f"{i}")
        _rdr_per_batch(res["per_batch"], key=f"{i}")
        with st.expander("Per-batch RDR table"):
            st.dataframe(res["per_batch"].style.format(
                {"mean_r": "{:.3f}", "mean_abs_dev": "{:.3f}",
                 "hellinger2": "{:.4f}"}), width="stretch", key=f"rdr_tbl_{i}")
        summary.append(dict(
            model=lab, global_hellinger2=res["global_hellinger2"],
            final_hellinger2=agg["final_hellinger2"],
            final_mean_r=agg["final_mean_r"],
            final_mean_abs_dev=agg["final_mean_abs_dev"]))
        history.record("rdr", dict(
            ref=Path(cfg["ref"]).name, model=lab, weighting=weighting,
            global_hellinger2=round(res["global_hellinger2"], 5),
            final_hellinger2=round(agg["final_hellinger2"], 5),
            final_mean_abs_dev=round(agg["final_mean_abs_dev"], 4),
            n_folds=int(n_folds), cap=cfg["cap"], seed=cfg["seed"],
            gen_mode=cfg["gen_mode"], n_draws=cfg["n_draws"]))
    bar.empty()
    if len(summary) > 1:
        st.subheader("Model comparison (lower Hellinger = closer to real)")
        df = pd.DataFrame(summary).sort_values("global_hellinger2").set_index("model")
        st.dataframe(df.style.format(
            {"global_hellinger2": "{:.4f}", "final_hellinger2": "{:.4f}",
             "final_mean_r": "{:.3f}", "final_mean_abs_dev": "{:.3f}"}),
            width="stretch")
        fig = px.bar(df.reset_index(), x="model", y="global_hellinger2",
                     title="Global Hellinger H²(p, m) per model (lower = better)")
        fig.add_hline(y=rdr.MAX_HELLINGER2, line_dash="dot", line_color="gray")
        show_plot(fig, width="stretch", key="rdr_summary_bar")


def page_compare():
    st.header("Distribution comparison")
    st.caption(
        "Compare any two or more groups of samples — different metadata cuts "
        "of the same cohort, or an uploaded cohort against real data — across "
        "every distribution-difference measure in the dashboard: **MMD²** "
        "(kernel two-sample distance, all pairs at once), **RDR** (relative "
        "density ratio / Hellinger², one pair at a time), **alpha diversity** "
        "(pairwise KS test on a chosen metric), and **beta diversity** "
        "(within- vs. between-group distance). Pick the data source, filters, "
        "and grouping once below; every sub-tab reuses the same groups.")
    tab_cmp, tab_models = ((st.container(), None) if MODEL_FREE else
                           st.tabs(["Compare groups", "Real vs models"]))
    with tab_cmp:
        picked = _compare_group_picker("cmp")
        if picked is not None:
            source, ds, props, meta, groups = picked
            t_mmd, t_rdr, t_alpha, t_beta = st.tabs(
                ["MMD²", "RDR", "Alpha diversity", "Beta diversity"])
            with t_mmd:
                _mmd_compare(source, groups, props)
            with t_rdr:
                _rdr_compare(source, groups, props, meta, ds)
            with t_alpha:
                _alpha_compare(groups, props)
            with t_beta:
                _beta_compare(groups, props)
    if tab_models is not None:
        with tab_models:
            st.caption("Real-vs-generated fidelity ranking across trained "
                      "model checkpoints (needs torch + `outputs/`).")
            t_mmd_m, t_rdr_m = st.tabs(["MMD²", "RDR"])
            with t_mmd_m:
                _mmd_models()
            with t_rdr_m:
                _rdr_models()
    history.render("mmd", "MMD² run history")
    history.render("rdr", "RDR run history")


# ── Section: Batch space (z / v) — the b_n analog of the u/z tab ────────────────
def _latent_batchfree_tab():
    """Batch-free space — the u latent and the compositions decoded from it."""
    import numpy as np
    import matplotlib.pyplot as plt
    st.caption(
        "Real samples mapped into the **batch-free space**, coloured by batch, to check "
        "the batches **mixing**. For every VAE-family model this is now EXACT rather "
        "than a post-hoc correction: the encoder is FiLM-conditioned on the batch and "
        "the decoder never sees it, so **u** is batch-corrected by construction and "
        "everything batch-specific has to travel through the u→z residual. Models "
        "without an encoder fall back to their own decomposition: LTN-PG → mixed-effects "
        "residual at the grand mean; DTMM → per-batch node offset removed; MB-GAN → "
        "best-effort generated at a reference batch. Lower **batch silhouette** ⇒ more "
        "mixed.")

    if not models.torch_available():
        st.info("Install torch to use this page."); return
    all_runs = models.find_model_runs()
    if not all_runs:
        st.info("No trained models found under outputs/."); return
    c0, c1, c2 = st.columns([3, 1, 1])
    names = [r["name"] for r in all_runs]
    pick = c0.selectbox("Run", names, key="bf_run")
    run = next(r for r in all_runs if r["name"] == pick)
    run_path = run["path"]
    n_batches_raw = int(run.get("n_batches", 8))
    nb = max(2, n_batches_raw)
    # cMD defaults to ALL batches; HMC to the top 10% (a global sample cap below
    # keeps the O(N²) PCoA feasible either way).
    if nb <= 2:
        c1.caption(f"Top batches: {nb} (cohort has {n_batches_raw})")
        top_n = nb
    else:
        top_n = c1.slider("Top batches", 2, nb,
                          default_top_batches(nb, run.get("source")),
                          key=f"bf_topn_{nb}")
    cap = c2.slider("Cap / batch", 50, 500, 200, step=50, key="bf_cap")
    if st.button("🔄 Rescan checkpoints", key="bf_rescan"):
        models.clear_run_caches(); st.rerun()

    import torch
    from lib import diversity
    try:
        from sklearn.metrics import silhouette_score
    except Exception:
        silhouette_score = None

    try:
        model, mtype = models._model(run_path, run_path)
        _, bundle = models._bundle(run_path)
    except Exception as e:
        st.error(f"Could not load this run: {e}"); return

    counts_all, b_all = bundle["dataset"].counts, bundle["b_n"]
    md = bundle["metadata"]
    idx2lab = (md.groupby("batch_idx")["batch_label"].first().to_dict()
               if "batch_label" in md.columns else {})
    batch_ids = [t[0] for t in models.top_batches(run_path, top_n, "size", 0)]
    rng = np.random.default_rng(0)
    rows = []
    for bid in batch_ids:
        r = torch.where(b_all == bid)[0].numpy()
        if len(r) > cap:
            r = rng.choice(r, cap, replace=False)
        rows.append(r)
    rows = np.concatenate(rows) if rows else np.array([], dtype=int)
    if len(rows) < 4:
        st.warning("Not enough samples in the selected batches."); return
    # Bray–Curtis PCoA is O(N²); cap the pooled sample for feasibility when ALL
    # batches are selected on a many-batch cohort (e.g. HMC's 390 projects).
    PCOA_CAP = 4000
    if len(rows) > PCOA_CAP:
        # stratified across batches → a representative slice of every selected batch
        rows = rows[_stratified_subsample(b_all[rows].cpu().numpy(), PCOA_CAP, seed=0)]
        st.caption(f"Subsampled to ≤{PCOA_CAP:,} samples, evenly across the selected "
                   "batches, for the O(N²) ordination.")
    c_t, b_t = counts_all[rows], b_all[rows]
    real_props = (c_t / c_t.sum(1, keepdim=True)).cpu().numpy()
    labels = np.array([str(idx2lab.get(int(x), int(x))) for x in b_t.cpu().numpy()])

    latent_ok = models.latent_supported(mtype)
    z_np = None
    if latent_ok:
        with st.spinner("Encoding → u (the batch-corrected latent)…"):
            try:
                z_np, _ = models._encode_uz(model, c_t.cpu().numpy(), b_t.cpu().numpy())
            except Exception as e:
                st.error(f"u-latent encoding failed for {models.nice_name(mtype)}: {e}")
                return
        kind = "latent"
        note = ("u = the encoder posterior mean. The decoder is covariate-free, so all "
                "batch structure lives in the u→z residual and u is batch-corrected by "
                "construction")
    else:
        with st.spinner("Computing batch-free compositions…"):
            try:
                bf = model.reconstruct(c_t, b_t, cov_free=True)
                bf = bf.cpu().numpy() if hasattr(bf, "cpu") else np.asarray(bf)
                kind, note = "exact", ("model's own covariate decomposition removed "
                                       "(cov_free reconstruction)")
            except Exception:
                try:
                    out = model.generate(0, len(rows), return_counts=False, cov_free=True)
                    bf = out.cpu().numpy() if hasattr(out, "cpu") else np.asarray(out)
                    bf = bf / bf.sum(1, keepdims=True)
                    kind, note = "generated", ("no encoder: GENERATED samples at the "
                                               "reference batch, not a real-sample debatch")
                except Exception as e:
                    st.error(f"Batch-free view failed for {models.nice_name(mtype)}: {e}")
                    return

    badge = {"exact": "✅ exact (model's own covariate decomposition)",
             "generated": "⚠️ best-effort (generated, not real-sample debatch)",
             "latent": "✅ exact (u latent; the decoder never sees the batch)"}.get(kind, kind)
    st.markdown(f"**{models.nice_name(mtype)}** · {badge} — {note}")

    def _ord_props(P):
        D = diversity.bray_curtis_matrix(P)
        xy, _ = diversity.pcoa(D)
        sil = (silhouette_score(xy, labels) if silhouette_score is not None
               and len(set(labels)) > 1 else float("nan"))
        return xy, sil

    def _ord_latent(Z):
        xy, _, _ = _latent_embed_2d(Z, np.zeros((0, Z.shape[1])), "PCA")
        sil = (silhouette_score(xy, labels) if silhouette_score is not None
               and len(set(labels)) > 1 else float("nan"))
        return xy, sil

    xy_real, sil_real = _ord_props(real_props)
    xy_bf, sil_bf = _ord_latent(z_np) if latent_ok else _ord_props(bf)
    right_title = "BATCH-FREE latent (u)" if latent_ok else "BATCH-FREE compositions"
    uniq = sorted(set(labels))
    cmap = plt.get_cmap("tab20" if len(uniq) > 10 else "tab10")
    col = {b: cmap(i % cmap.N) for i, b in enumerate(uniq)}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), sharex=False)
    for a, xy, ttl, sil in ((ax[0], xy_real, "REAL compositions", sil_real),
                            (ax[1], xy_bf, right_title, sil_bf)):
        for bl in uniq:
            m = labels == bl
            a.scatter(xy[m, 0], xy[m, 1], s=8, color=col[bl], label=bl, alpha=0.6, lw=0)
        a.set_title(f"{ttl}\nbatch silhouette = {sil:.3f}" +
                    (" (lower = mixed)" if a is ax[1] else ""))
        a.set_xticks([]); a.set_yticks([])
    ax[1].legend(fontsize=6, markerscale=1.5, ncol=1, loc="center left",
                 bbox_to_anchor=(1.0, 0.5), title="batch")
    fig.suptitle("Does batch-correction mix the batches?" +
                 (" (Bray–Curtis PCoA vs u-latent PCA)" if latent_ok else " (Bray–Curtis PCoA)"),
                 y=1.02)
    fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    if latent_ok:
        st.caption(f"REAL Bray–Curtis batch silhouette **{sil_real:.3f}**, u-latent "
                   f"Euclidean batch silhouette **{sil_bf:.3f}** — different metrics "
                   "(compositions vs latent), so read the drop qualitatively (u should "
                   "look far more mixed), not as a directly comparable delta.")
    else:
        d = sil_real - sil_bf
        st.caption(f"Batch silhouette **{sil_real:.3f} → {sil_bf:.3f}** "
                   f"({'✓ batches mix more' if d > 0 else '× no improvement'}; Δ={d:+.3f}).")

def page_scoreboard():
    """Spreadsheet-style view of every scored run: filter, sort, export."""
    st.header("Scoreboard")
    st.caption("Every scored run in one table. Filter on the left, sort by clicking "
               "a column header, then export what you selected.")

    df = scoreboard.load_scoreboard()
    if df.empty:
        st.info("No scored runs found. Run `experiments/score_one.py --config <cfg>` "
                "to produce a metrics.json, then hit Rescan below.")
        if st.button("🔄 Rescan"):
            scoreboard.load_scoreboard.clear()
            st.rerun()
        return

    with st.sidebar:
        st.subheader("Scoreboard filters")
        if st.button("🔄 Rescan scored runs"):
            scoreboard.load_scoreboard.clear()
            st.rerun()

        f = df.copy()
        # categorical filters, only offered where there is something to choose
        for col, label in [("cohort", "Cohort"), ("likelihood", "Likelihood"),
                           ("inference", "Fitting"), ("set", "Config set"),
                           ("gen_mode", "Generation mode"), ("model", "Model type")]:
            if col not in f.columns:
                continue
            opts = sorted(x for x in f[col].dropna().unique() if str(x) != "")
            if len(opts) < 2:
                continue
            sel = st.multiselect(label, opts, default=[], key=f"sb_{col}")
            if sel:
                f = f[f[col].isin(sel)]

        q = st.text_input("Run name contains", "", key="sb_q").strip()
        if q:
            f = f[f["run"].str.contains(q, case=False, na=False)]

        # numeric range filters on whichever metrics the user picks
        num_cols = [c for c in f.columns
                    if pd.api.types.is_numeric_dtype(f[c]) and f[c].notna().any()]
        pick = st.multiselect("Numeric filters",
                              [scoreboard.PRETTY.get(c, c) for c in num_cols],
                              default=[], key="sb_numpick")
        inv = {scoreboard.PRETTY.get(c, c): c for c in num_cols}
        for lab in pick:
            c = inv[lab]
            lo, hi = float(f[c].min()), float(f[c].max())
            if not (lo < hi):
                continue
            a, b = st.slider(lab, lo, hi, (lo, hi), key=f"sb_rng_{c}")
            f = f[f[c].between(a, b)]

    left, right = st.columns([3, 1])
    with right:
        st.metric("Runs shown", f"{len(f):,}", delta=f"{len(f) - len(df):,}"
                  if len(f) != len(df) else None)
        default_sort = next((c for c in scoreboard.HEADLINE if c in f.columns), f.columns[0])
        sort_by = st.selectbox("Sort by",
                               [scoreboard.PRETTY.get(c, c) for c in f.columns],
                               index=list(f.columns).index(default_sort),
                               key="sb_sort")
        asc = st.radio("Order", ["Ascending (best first for distances)", "Descending"],
                       index=0, key="sb_asc").startswith("Asc")
        compact = st.checkbox("Compact columns", value=True, key="sb_compact",
                              help="Show the identifying columns plus the headline "
                                   "metrics only. Uncheck for every column.")

    inv_all = {scoreboard.PRETTY.get(c, c): c for c in f.columns}
    f = f.sort_values(inv_all[sort_by], ascending=asc, na_position="last")

    show = f
    if compact:
        keep = [c for c in ["cohort", "run", "likelihood", "inference", "variant"]
                if c in f.columns] + [c for c in scoreboard.HEADLINE if c in f.columns]
        show = f[keep]

    with left:
        st.dataframe(
            show.rename(columns=scoreboard.PRETTY),
            use_container_width=True, hide_index=True, height=560,
            column_config={
                scoreboard.PRETTY.get(c, c): st.column_config.NumberColumn(format="%.5f")
                for c in show.columns if pd.api.types.is_numeric_dtype(show[c])
            },
        )
        st.download_button("⬇ Download this view (CSV)",
                           show.to_csv(index=False).encode(),
                           file_name="scoreboard.csv", mime="text/csv")

    # weighting comparison: the same metric under every batch-weighting scheme
    groups = scoreboard.weighting_columns(f)
    if groups:
        with st.expander("Compare batch-weighting schemes", expanded=False):
            st.caption("Each headline metric averages a PER-STUDY value. These are the "
                       "same runs re-aggregated with studies weighted equally, by sample "
                       "count, by √n, by log n, and by 1/n. A ranking that survives all "
                       "five does not depend on how studies are counted.")
            met = st.selectbox("Metric", sorted(groups), key="sb_wmet")
            cols = groups[met]
            idc = [c for c in ("cohort", "run") if c in f.columns]
            st.dataframe(f[idc + cols].rename(
                columns={c: c.split("_w_")[-1] for c in cols}),
                use_container_width=True, hide_index=True, height=320)


PAGES = {
    "Data": page_eda,
    "Trees": page_trees,
    "Alpha diversity": page_alpha,
    "Beta diversity": page_beta,
    "Latent (u/z)": page_latent,
    "Classifier test": page_c2st,
    "Distribution comparison": page_compare,
    "Training curves": page_training,
    "Evaluation plots": page_eval,
    "Scoreboard": page_scoreboard,
    "Run control": page_runs,
}
# these pages exist only to browse/launch trained-model artifacts (checkpoints,
# training curves, eval images, job control) — drop them entirely in public
# mode rather than just hiding the "Real vs models" tabs above.
MODEL_ONLY_PAGES = ("Latent (u/z)", "Training curves",
                    "Evaluation plots", "Scoreboard", "Run control")
if MODEL_FREE:
    PAGES = {k: v for k, v in PAGES.items() if k not in MODEL_ONLY_PAGES}

AUTH_REQUIRED = os.environ.get("DASHBOARD_REQUIRE_AUTH", "0").strip().lower() in {
                                   "1", "true", "yes", "on"}
workspace.require_auth(AUTH_REQUIRED)

st.sidebar.title("cmd_eda")
workspace.render_account_controls(AUTH_REQUIRED)
workspace.render_view_loader()
# A section that no longer exists (a removed page, or a saved view / live session
# that still names one) would make the radio raise on a session_state value
# outside its options — drop it and fall back to the first page instead.
if st.session_state.get("dashboard_section") not in PAGES:
    st.session_state.pop("dashboard_section", None)
choice = st.sidebar.radio("Section", list(PAGES), key="dashboard_section")
st.sidebar.caption("Public · cMD + HMC" if MODEL_FREE
                   else "Local dashboard · cMD + HMC")
if not MODEL_FREE:
    # local-only: spawns a replacement process on this same host/port, which
    # only makes sense when you own the process lifecycle. On a managed host
    # (e.g. Streamlit Community Cloud's container), os._exit(0) here tears
    # down the whole container/pid-namespace before the detached child can
    # take over the port, so the "restart" just kills the session — use the
    # host's own reboot/redeploy control instead.
    with st.sidebar.expander("Server", expanded=False):
        armed = st.checkbox("Arm restart", key="restart_arm")
        if st.button("Restart server", key="restart_server", disabled=not armed,
                     type="primary"):
            st.warning("Restarting Streamlit server...")
            restart_streamlit_server()
PAGES[choice]()
workspace.render_view_save(choice)
