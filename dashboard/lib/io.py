"""Cached data access for the two microbiome sources (cMD + HMC).

Everything here is wrapped in ``st.cache_data`` / ``st.cache_resource`` so the
heavy parquet / gzip reads happen once per parameter set.  Both sources are
exposed through :func:`get_dataset`, which returns a uniform bundle:

    {
      "props":     DataFrame (samples x taxa, row-normalised proportions),
      "meta":      DataFrame (aligned, same index as props),
      "batch_col": str,                # primary batch/study column
      "cat_cols":  list[str],          # categorical columns good for colouring
      "taxa":      list[str],          # column order of `props`
      "name":      str,
    }
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import streamlit as st

from .paths import CMD_DIR, HMC_DIR, OUTPUTS_DIR, ASSETS_DIR

# ── curatedMetagenomicData ────────────────────────────────────────────────────

CMD_CAT_COLS = [
    "study_name", "disease", "study_condition", "country", "non_westernized",
    "age_category", "gender", "body_site", "antibiotics_current_use",
    "sequencing_platform",
]


# Numeric-but-not-quantitative columns (identifiers / accessions) to skip.
_NUMERIC_ID_BLOCKLIST = {
    "pmid", "ncbi_accession", "subject_id", "sample_id", "srr", "srs", "srx",
    "run_accession", "biosample_accession",
}


def numeric_columns(meta: pd.DataFrame, min_frac: float = 0.5,
                    min_unique: int = 12) -> list:
    """Names of quantitative (continuous) metadata columns.

    A column qualifies if it is mostly numeric-coercible (≥ ``min_frac`` non-null
    once coerced) and has ≥ ``min_unique`` distinct values, so small integer
    code-sets stay categorical.  ID/accession columns are excluded by name.
    """
    out = []
    for c in meta.columns:
        lc = str(c).lower()
        if lc in _NUMERIC_ID_BLOCKLIST or lc.endswith("_id"):
            continue
        s = pd.to_numeric(meta[c], errors="coerce")
        if s.notna().mean() >= min_frac and s.nunique() >= min_unique:
            out.append(c)
    return out


# batch-ranking criteria shared by every "pick batches" control in the dashboard
# (model_comparison_controls + the real-ordination batch multiselect).
BATCH_SORTS = {"Batch size": "size",
               "Non-healthy count": "non_healthy",
               "Non-healthy fraction": "non_healthy_frac"}


def is_non_healthy(disease_series: pd.Series) -> pd.Series:
    """Boolean Series: True where the (possibly multi-label) disease/condition
    value is anything other than exactly 'healthy' (case-insensitive)."""
    return ~(disease_series.astype("string").fillna("unknown")
             .str.strip().str.lower().eq("healthy"))


def rank_batches(meta: pd.DataFrame, batch_col: str, disease_col: str | None,
                 sort_by: str = "size") -> pd.Series:
    """Per-batch score for ``sort_by``, sorted descending (index = batch value).

    'non_healthy' / 'non_healthy_frac' need a disease column and fall back to
    'size' when ``disease_col`` is None (e.g. HMC has no per-sample disease info).
    """
    cnt = meta[batch_col].astype(str).value_counts()
    if sort_by == "size" or disease_col is None:
        return cnt.sort_values(ascending=False)
    nh = (is_non_healthy(meta[disease_col])
          .groupby(meta[batch_col].astype(str)).sum().reindex(cnt.index).fillna(0))
    score = (nh / cnt) if sort_by == "non_healthy_frac" else nh
    return score.sort_values(ascending=False)


def grouped_category_order(values, sep: str = ";") -> list[str]:
    """Category order for (possibly multi-label) string values that groups
    combos next to the single-label entries they share a component with.

    Plotly's default legend/axis order is first-appearance in the data, which
    scatters e.g. 'IGT' away from 'IGT;MS' and 'CAD;T2D' away from 'HF;CAD;T2D'.
    Sort key = the value's sorted, lower-cased component tuple, so combos sharing
    a token land adjacent to it. Degenerates to plain alphabetical for ordinary
    (single-token) categorical columns, so it's safe to apply everywhere.
    """
    uniq = pd.unique(pd.Series(values).astype(str))
    def key(v: str):
        return tuple(sorted(t.strip().lower() for t in v.split(sep) if t.strip()))
    return sorted(uniq, key=key)


def multilabel_onehot(series: pd.Series, sep: str = ";") -> pd.DataFrame:
    """One-hot encode a (possibly multi-label) categorical column.

    Values like ``'CAD;T2D'`` or ``'ascites;cirrhosis;hepatitis'`` are split on
    ``sep`` so a sample with several diseases contributes a True to each.  Returns
    a boolean DataFrame (samples x label) aligned to ``series.index``.
    """
    s = (series.fillna("unknown").astype(str)
         .str.replace(r"\s*;\s*", ";", regex=True).str.strip())
    oh = s.str.get_dummies(sep=sep)
    oh.index = series.index
    return oh.astype(bool)


# ── one observation per subject ───────────────────────────────────────────────
#: metadata column holding the participant id (cMD). Mirrors the training-side
#: ``subject_col`` default in :func:`dataset.load_and_preprocess`.
SUBJECT_COL = "subject_id"


def subject_column(meta: pd.DataFrame, subject_col: str = SUBJECT_COL) -> str | None:
    """``subject_col`` if this frame carries usable subject ids, else None.

    HMC ships no per-sample subject id (its loader sets ``subj_n=None``), so every
    control offering per-subject de-duplication has to degrade gracefully rather
    than silently doing nothing.
    """
    if subject_col not in meta.columns:
        return None
    return subject_col if meta[subject_col].notna().any() else None


def one_per_subject_mask(meta: pd.DataFrame, subject_col: str = SUBJECT_COL,
                         batch_col: str | None = None, seed: int = 0) -> np.ndarray:
    """Boolean keep-mask retaining ONE seeded-random row per subject.

    Repeated (longitudinal) sampling of the same participant makes every
    "one row = one independent observation" statistic — richness/diversity
    distributions, C2ST, MMD², batch silhouettes — count some individuals many
    times over. This draws a single observation per subject instead, the viewing
    analog of the training-side ``one_per_subject`` config flag
    (``dataset._one_per_subject``).

    Subjects are keyed by **(batch, subject id)**, not the id alone: cMD ids are
    study-local, and 22,584 samples carry 14,855 distinct ``subject_id`` values
    against 15,076 distinct (study, subject) pairs — so keying on the id alone
    would merge 221 pairs of unrelated participants into one. Missing ids are
    treated as singletons (kept), never pooled into one "NA subject".

    Returns an all-True mask when there is no usable subject column.
    """
    n = len(meta)
    if n == 0 or subject_column(meta, subject_col) is None:
        return np.ones(n, dtype=bool)
    subj = meta[subject_col].astype("string").to_numpy(dtype=object)
    singleton = np.array([f"__row{i}" for i in range(n)], dtype=object)
    key = np.where(pd.isna(subj), singleton, subj)
    if batch_col and batch_col in meta.columns:
        b = meta[batch_col].astype("string").fillna("NA").to_numpy(dtype=object)
        key = np.char.add(np.char.add(b.astype(str), "||"), key.astype(str))
    df = pd.DataFrame({"_key": key, "_pos": np.arange(n)})
    kept = (df.groupby("_key", sort=False)
              .sample(n=1, random_state=int(seed))["_pos"].to_numpy())
    mask = np.zeros(n, dtype=bool)
    mask[kept] = True
    return mask


def one_per_subject_keep(meta: pd.DataFrame, keep: np.ndarray,
                         subject_col: str = SUBJECT_COL,
                         batch_col: str | None = None,
                         seed: int = 0) -> np.ndarray:
    """``keep`` ANDed with a one-row-per-subject draw taken WITHIN the kept rows.

    Order matters: de-duplicating over the whole table and only then applying the
    cohort filters would drop a subject entirely whenever their randomly chosen
    row failed the filter. Drawing inside the filtered cohort keeps every subject
    that has at least one qualifying sample — the same distinction the training
    side exposes as ``dedup_before_cohort_filter`` (default False = this order).
    """
    idx = np.flatnonzero(keep)
    if idx.size == 0:
        return keep
    sub = one_per_subject_mask(meta.iloc[idx], subject_col, batch_col, seed)
    out = np.zeros(len(meta), dtype=bool)
    out[idx[sub]] = True
    return out


@st.cache_data(show_spinner="Loading cMD metadata…")
def load_cmd_metadata() -> pd.DataFrame:
    md = pd.read_parquet(CMD_DIR / "sample_metadata.parquet")
    return md.set_index("sample_id")


@st.cache_data(show_spinner="Loading cMD taxonomy…")
def cmd_data_families() -> dict:
    """{taxon_id: family} from cMD taxonomy.parquet, for family-guarded synonyms."""
    p = CMD_DIR / "taxonomy.parquet"
    if not p.exists():
        return {}
    tx = pd.read_parquet(p, columns=["taxon_id", "family"])
    return {r.taxon_id: (r.family if isinstance(r.family, str) else "")
            for r in tx.itertuples()}


@st.cache_data(show_spinner="Loading cMD abundance table…")
def load_cmd_abundance() -> pd.DataFrame:
    ab = pd.read_parquet(CMD_DIR / "relative_abundance.parquet").set_index("sample_id")
    # Columns are 'species:Genus species'; downcast to save memory.
    return ab.astype(np.float32)


@st.cache_data(show_spinner="Building cMD dataset…")
def get_cmd_dataset(body_site: str = "stool",
                    min_prevalence: float = 0.15,
                    max_taxa: int = 0) -> dict:
    md = load_cmd_metadata()
    ab = load_cmd_abundance()
    common = md.index.intersection(ab.index)
    md, ab = md.loc[common], ab.loc[common]

    if body_site and body_site != "(all)" and "body_site" in md.columns:
        keep = md["body_site"] == body_site
        md, ab = md[keep], ab[keep]

    ab = ab.div(ab.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    prev = (ab > 0).mean(axis=0)
    keep_taxa = prev[prev >= min_prevalence].sort_values(ascending=False)
    if max_taxa and max_taxa > 0:
        keep_taxa = keep_taxa.head(max_taxa)
    ab = ab[keep_taxa.index]

    row_sums = ab.sum(axis=1)
    nz = row_sums > 0
    ab, md = ab[nz], md[nz]
    ab = ab.div(ab.sum(axis=1), axis=0).fillna(0.0)
    return dict(props=ab, meta=md, batch_col="study_name",
                cat_cols=[c for c in CMD_CAT_COLS if c in md.columns],
                num_cols=numeric_columns(md),
                disease_col="disease" if "disease" in md.columns else None,
                taxa=list(ab.columns), name="cMD")


# ── Human Microbiome Compendium ───────────────────────────────────────────────

HMC_CAT_COLS = ["project", "region", "condition", "sample_type",
                "library_strategy", "instrument"]


CMD_REQUIRED_FILES = ("sample_metadata.parquet", "relative_abundance.parquet")
HMC_REQUIRED_FILES = ("sample_metadata.tsv", "projects.csv", "taxonomic_table.csv.gz")


# Committed compact HMC EDA subsample (assets/hmc_eda/) — lets the public/cloud
# dashboard (where the 739M raw hmc_data/ is gitignored) still serve the
# model-free Data / Alpha / Beta / Sparsity pages for HMC. Built by
# dashboard/build_hmc_eda_artifact.py; io.get_hmc_dataset falls back to it when
# the raw table is absent.
_HMC_EDA_ARTIFACT = ASSETS_DIR / "hmc_eda"


def _hmc_artifact_available() -> bool:
    return ((_HMC_EDA_ARTIFACT / "props.parquet").exists()
            and (_HMC_EDA_ARTIFACT / "meta.json").exists())


def _hmc_raw_available() -> bool:
    return all((HMC_DIR / name).exists() for name in HMC_REQUIRED_FILES)


def missing_data_files(source: str) -> list[Path]:
    """Required data files missing for a dashboard source."""
    if source == "cmd":
        return [CMD_DIR / name for name in CMD_REQUIRED_FILES
                if not (CMD_DIR / name).exists()]
    if source == "hmc":
        raw_missing = [HMC_DIR / name for name in HMC_REQUIRED_FILES
                       if not (HMC_DIR / name).exists()]
        # the committed EDA artifact makes HMC available even without raw data
        return [] if (not raw_missing or _hmc_artifact_available()) else raw_missing
    raise ValueError(f"unknown source {source!r}")


def dataset_available(source: str) -> bool:
    return not missing_data_files(source)


@st.cache_data(show_spinner="Loading HMC metadata…")
def load_hmc_metadata() -> pd.DataFrame:
    md = pd.read_csv(HMC_DIR / "sample_metadata.tsv", sep="\t")
    md["sample"] = md["project"].astype(str) + "_" + md["srr"].astype(str)
    proj = pd.read_csv(HMC_DIR / "projects.csv")
    keep = [c for c in ["project", "sample_type", "condition"] if c in proj.columns]
    md = md.merge(proj[keep], on="project", how="left")
    return md.set_index("sample")


# Local mirror of taxonomic_table.csv.gz in Parquet — a columnar re-read is
# roughly an order of magnitude faster than re-parsing the ~168k x 4,681
# gzipped CSV every time (measured ~69s for a full CSV scan on this box vs a
# few seconds from Parquet). The table is grouped by project (the first 20k
# rows cover only ~46 of ~482 projects), so a representative sample genuinely
# needs to scan close to the whole file — the fix is making that scan fast,
# not skipping it.
_HMC_CACHE_DIR = OUTPUTS_DIR / ".dashboard_cache"


def _hmc_parquet_path() -> Path:
    return _HMC_CACHE_DIR / "hmc_taxonomic_table.parquet"


def _ensure_hmc_parquet() -> Path:
    """Build the Parquet mirror if missing or older than the source CSV.

    Chunked read -> chunked write (never holds more than one ~20k-row chunk
    in memory), same memory-safe philosophy as the training-side HMC loader
    (see ``src/treevae/hmc.py``). One-time cost (~1 min); every load after
    this reads from the fast mirror instead.
    """
    src = HMC_DIR / "taxonomic_table.csv.gz"
    dst = _hmc_parquet_path()
    if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(f".{os.getpid()}.tmp")
    bar = st.progress(0.0, text="Converting HMC table to Parquet (one-time)…")
    writer = None
    try:
        rows_done = 0
        for chunk in pd.read_csv(src, compression="gzip", chunksize=20_000):
            chunk = chunk.drop(columns=[c for c in chunk.columns
                                        if c.startswith("Unnamed")], errors="ignore")
            taxa_cols = [c for c in chunk.columns if c != "sample"]
            chunk[taxa_cols] = chunk[taxa_cols].astype(np.float32)
            table = pa.Table.from_pandas(chunk, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(str(tmp), table.schema, compression="snappy")
            writer.write_table(table)
            rows_done += len(chunk)
            bar.progress(min(rows_done / 168_464, 0.99),
                        text=f"Converting HMC table to Parquet… {rows_done:,} rows")
    finally:
        if writer is not None:
            writer.close()
    tmp.replace(dst)                       # atomic on the same filesystem
    bar.empty()
    return dst


@st.cache_data(show_spinner="Loading HMC counts (subsample)…")
def _hmc_raw_subsample(max_samples: int, stool_only: bool, seed: int
                       ) -> tuple[pd.DataFrame, int]:
    """The expensive part of the HMC loader — cached INDEPENDENTLY of
    ``min_prevalence`` so tweaking the prevalence slider (the control most
    used) reuses this instead of re-scanning the source table on every tweak.

    Randomly picks up to ``max_samples`` eligible sample IDs (pass 1, a
    single cheap column read), then reads only the matching rows out of the
    Parquet mirror (pass 2, stopping once every chosen ID is found) — memory
    stays bounded to ~max_samples rows throughout, and the random draw spans
    the WHOLE eligible pool (not just the first chunks), so the sample stays
    representative across all ~482 projects. Returns (raw counts DataFrame
    indexed by sample, n_total_stool_eligible).
    """
    md = load_hmc_metadata()
    if stool_only and "sample_type" in md.columns:
        st_mask = md["sample_type"].fillna("").str.lower().str.contains("stool")
        keep_samples = set(md.index[st_mask])
    else:
        keep_samples = set(md.index)

    path = _ensure_hmc_parquet()
    ids = pd.read_parquet(path, columns=["sample"])["sample"]
    eligible = ids[ids.isin(keep_samples)]
    if eligible.empty:
        raise RuntimeError("No HMC samples matched the stool filter.")
    rng = np.random.default_rng(seed)
    n = min(max_samples, len(eligible))
    chosen = set(rng.choice(eligible.to_numpy(), size=n, replace=False))

    pf = pq.ParquetFile(path)
    blocks, found = [], 0
    for batch in pf.iter_batches(batch_size=20_000):
        chunk = batch.to_pandas()
        sel = chunk[chunk["sample"].isin(chosen)]
        if len(sel):
            blocks.append(sel)
            found += len(sel)
        if found >= n:
            break
    df = pd.concat(blocks, ignore_index=True).set_index("sample")
    return df, len(keep_samples)


@st.cache_data(show_spinner="Loading HMC EDA sample…")
def _hmc_dataset_from_artifact(max_samples: int, min_prevalence: float,
                               seed: int = 42) -> dict:
    """Serve the committed compact HMC EDA subsample (assets/hmc_eda/) when the
    raw hmc_data/ table is absent (public/cloud deployment). Re-applies the
    prevalence filter (the artifact is stored at its floor, so sliders can only
    raise it) and caps to max_samples, mirroring get_hmc_dataset's output."""
    import json
    props = pd.read_parquet(_HMC_EDA_ARTIFACT / "props.parquet")
    meta = pd.read_parquet(_HMC_EDA_ARTIFACT / "meta.parquet")
    info = json.loads((_HMC_EDA_ARTIFACT / "meta.json").read_text())
    prev = (props > 0).mean(axis=0)
    floor = max(float(min_prevalence), float(info.get("min_prevalence_floor", 0.15)))
    keep = prev[prev >= floor].sort_values(ascending=False).index
    props = props[keep]
    props = props[props.sum(axis=1) > 0]
    props = props.div(props.sum(axis=1), axis=0).fillna(0.0)
    if len(props) > max_samples:
        idx = np.random.default_rng(seed).choice(len(props), max_samples, replace=False)
        props = props.iloc[np.sort(idx)]
    meta = meta.loc[props.index]
    return dict(props=props, meta=meta, batch_col=info["batch_col"],
                cat_cols=[c for c in info["cat_cols"] if c in meta.columns],
                num_cols=[c for c in info.get("num_cols", []) if c in meta.columns],
                disease_col=info.get("disease_col"),
                taxa=list(props.columns), name=info.get("name", "HMC"),
                n_total_stool=int(info.get("n_total_stool", len(props))))


@st.cache_data(show_spinner="Building HMC dataset…")
def get_hmc_dataset(max_samples: int = 5000,
                    min_prevalence: float = 0.15,
                    stool_only: bool = True,
                    seed: int = 42) -> dict:
    if not _hmc_raw_available() and _hmc_artifact_available():
        return _hmc_dataset_from_artifact(max_samples, min_prevalence, seed)
    md = load_hmc_metadata()
    df, n_total_stool = _hmc_raw_subsample(max_samples, stool_only, seed)

    taxa_cols = [c for c in df.columns if c != "sample"]
    counts = df[taxa_cols].astype(np.float32).fillna(0.0)
    props = counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    prev = (props > 0).mean(axis=0)
    keep_taxa = prev[prev >= min_prevalence].sort_values(ascending=False).index
    props = props[keep_taxa]

    nz = props.sum(axis=1) > 0
    props = props[nz]
    props = props.div(props.sum(axis=1), axis=0).fillna(0.0)
    meta = md.loc[props.index]
    return dict(props=props, meta=meta, batch_col="project",
                cat_cols=[c for c in HMC_CAT_COLS if c in meta.columns],
                num_cols=numeric_columns(meta),
                disease_col="condition" if "condition" in meta.columns else None,
                taxa=list(props.columns), name="HMC",
                n_total_stool=n_total_stool)


# ── Uniform entry point ───────────────────────────────────────────────────────

def get_dataset(source: str, **opts) -> dict:
    if source == "cmd":
        return get_cmd_dataset(
            body_site=opts.get("body_site", "stool"),
            min_prevalence=opts.get("min_prevalence", 0.15),
            max_taxa=opts.get("max_taxa", 0),
        )
    if source == "hmc":
        return get_hmc_dataset(
            max_samples=opts.get("max_samples", 5000),
            min_prevalence=opts.get("min_prevalence", 0.15),
            stool_only=opts.get("stool_only", True),
            seed=opts.get("seed", 42),
        )
    raise ValueError(f"unknown source {source!r}")
