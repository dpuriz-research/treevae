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

import numpy as np
import pandas as pd
import streamlit as st

from .paths import CMD_DIR, HMC_DIR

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


@st.cache_data(show_spinner="Loading HMC metadata…")
def load_hmc_metadata() -> pd.DataFrame:
    md = pd.read_csv(HMC_DIR / "sample_metadata.tsv", sep="\t")
    md["sample"] = md["project"].astype(str) + "_" + md["srr"].astype(str)
    proj = pd.read_csv(HMC_DIR / "projects.csv")
    keep = [c for c in ["project", "sample_type", "condition"] if c in proj.columns]
    md = md.merge(proj[keep], on="project", how="left")
    return md.set_index("sample")


@st.cache_data(show_spinner="Loading HMC abundance (chunked subsample)…")
def get_hmc_dataset(max_samples: int = 5000,
                    min_prevalence: float = 0.15,
                    stool_only: bool = True,
                    seed: int = 42) -> dict:
    md = load_hmc_metadata()
    if stool_only and "sample_type" in md.columns:
        st_mask = md["sample_type"].fillna("").str.lower().str.contains("stool")
        keep_samples = set(md.index[st_mask])
    else:
        keep_samples = set(md.index)

    rng = np.random.default_rng(seed)
    path = HMC_DIR / "taxonomic_table.csv.gz"
    chunks, total_seen, kept = [], 0, 0
    # Two-stage subsample: keep a per-chunk random fraction, hard-cap at the end.
    frac = min(1.0, (max_samples * 2.0) / 168_000)
    for chunk in pd.read_csv(path, compression="gzip", chunksize=20_000):
        chunk = chunk.drop(columns=[c for c in chunk.columns
                                    if c.startswith("Unnamed")], errors="ignore")
        chunk = chunk[chunk["sample"].isin(keep_samples)]
        total_seen += len(chunk)
        if len(chunk) == 0:
            continue
        mask = rng.random(len(chunk)) < frac
        sel = chunk[mask]
        if len(sel):
            chunks.append(sel)
            kept += len(sel)
        if kept >= max_samples * 3:
            break

    if not chunks:
        raise RuntimeError("No HMC samples matched the stool filter.")
    df = pd.concat(chunks, ignore_index=True).set_index("sample")
    if len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=seed)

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
                n_total_stool=len(keep_samples))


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
