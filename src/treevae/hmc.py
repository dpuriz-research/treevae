"""
treevae/hmc.py — Data + tree pipeline for the Human Microbiome Compendium (HMC).

The HMC (https://doi.org/10.1016/j.cell.2024.12.017) is a uniformly-processed
collection of 16S rRNA gut-microbiome samples.  It is shaped very differently
from curatedMetagenomicData (the default `treevae.data.build_dataset` source):

  - `taxonomic_table.csv.gz` — read counts, one row per sample, one column per
    *genus-level* taxon.  Column headers are full lineage strings,
    'Bacteria.Bacillota.Clostridia.Eubacteriales.Lachnospiraceae.Blautia';
    missing ranks are 'NA'.  The `sample` column is '{project}_{srr}'.
  - `sample_metadata.tsv` — per-sample metadata (project = BioProject = batch).
  - `projects.csv` — project-level metadata (`sample_type`, `condition`, …); the
    stool filter is applied here because body-site is annotated per project.

There is no species Newick tree, so the phylogeny is built directly from the
lineage strings with `build_taxonomy_tree` (genus-level taxonomy → binary tree).
Everything downstream (transform matrices, count sampling, the TreeRatioVAE) is
identical to the curatedMetagenomicData path, so `build_hmc_dataset` returns the
same bundle dict as `build_dataset` and trains with the same model/scripts.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .tree import (
    build_taxonomy_tree,
    prune_tree_to_genera,
    load_denovo_tree,
    build_transform_matrices,
    sample_counts,
    rarefy_depth,
)
from .data import (TreeVAEDataset, _batch_taxon_present,
                   _batch_taxon_prevalence, _batch_depth_pool)


#: Body sites (and non-in-vivo systems) that, mentioned ALONGSIDE "stool" in a
#: project's free-text sample_type, make that project unusable as a stool cohort.
#: Pass as ``sample_type_exclude`` -- see `_sample_type_excluded`.
NON_STOOL_SITE_KEYWORDS = [
    "swab", "saliva", "oral", "blood", "biops", "milk", "vagin", "skin", "serum",
    "mucos", "tissue", "aspirat", "small intestine", "rooms", "endothracheal",
    "brush", "lumen", "tumor", "scraping", "appendice", "esophageal",
    "cervicovaginal",
    # not in vivo / not human
    "in vitro", "shime", "simulated", "incubated", "mice", "mouse",
]


def _stool_projects(projects: pd.DataFrame, sample_type_kw: str) -> set:
    """Projects whose annotated sample_type contains ``sample_type_kw`` (e.g. 'stool')."""
    st = projects["sample_type"].fillna("").str.lower()
    keep = projects.loc[st.str.contains(sample_type_kw.lower()), "project"]
    return set(keep)


def _sample_type_excluded(projects: pd.DataFrame, keywords) -> set:
    """
    Projects whose ``sample_type`` mentions ANY of ``keywords`` (case-insensitive
    substrings).

    `sample_type` is project-level FREE TEXT, so the `sample_type="stool"`
    substring filter above keeps a project wholesale as soon as the string says
    "stool" anywhere -- including 41 MIXED-SITE projects that also collected
    another body site ('blood and stool', 'Hypopharyngeal aspirates and stools',
    'stool, milk, vaginal swab', ...) and 3 non-in-vivo ones ('incubated
    stool').  There is no per-sample body-site annotation anywhere in HMC, so the
    non-stool samples inside those projects CANNOT be separated out; the only
    defensible automatic rule is to drop the project.

    On the shipped projects.csv this reduces the 390 'stool'-matching projects to
    the 346 annotated purely 'stool' (145,955 -> 127,328 samples).
    """
    st = projects["sample_type"].fillna("").str.lower()
    hit = pd.Series(False, index=projects.index)
    for kw in keywords:
        hit |= st.str.contains(str(kw).lower(), regex=False)
    return set(projects.loc[hit, "project"])


def build_hmc_dataset(
    data_dir:        str,
    min_prevalence:  float = 0.15,
    sample_type:     str   = "stool",
    sample_type_exclude: list = None,
    min_depth:       int   = 0,
    # Per-row rarefaction, only on count_depth="observed" (see tree.rarefy_depth)
    rarefy_frac:     float = 1.0,
    min_rarefied_depth: int = 10,
    rarefy_soft_floor: float = None,     # smooth floor, see tree.rarefy_depth
    rarefy_soft_power: float = 4.0,
    min_richness:    int   = 0,
    count_depth            = 100_000,   # int, or "observed" for the real read counts
    seed:            int   = 42,
    exclude_studies: list  = None,
    regions:         list  = None,
    min_study_samples: int = 0,
    max_samples:     int   = None,
    chunksize:       int   = 20_000,
    tree_mode:       str   = "metaphlan",
    tree_path:       str   = None,
    batch_col              = "project",
    exact_taxa_filter: bool = True,
    exclude_fully_unclassified_taxa: bool = False,
    require_all_tree_taxa: bool = False,
) -> dict:
    """
    Build the HMC count dataset + tree transform artifacts.

    Parameters mirror ``treevae.data.build_dataset`` where they overlap.

    sample_type   : project-level body-site keyword (substring, case-insensitive);
                    None keeps every project.
    sample_type_exclude : keywords that DISQUALIFY a project even if it matched
                    ``sample_type`` -- the mixed-site / non-in-vivo cut described
                    in `_sample_type_excluded`. Pass
                    ``NON_STOOL_SITE_KEYWORDS`` for the standard stool cohort.
    min_depth     : per-sample QC -- drop samples with fewer than this many total
                    reads, counted over ALL taxon columns (raw sequencing depth,
                    BEFORE the prevalence filter selects K taxa). Depth in HMC
                    spans 1 read to 9.75M (median 36.5k, 1st pct 132). This
                    matters more than the raw sample count suggests because
                    ``count_depth`` RESAMPLES every row to a fixed depth from its
                    relative abundances: without this filter a 12-read sample is
                    inflated into a 100,000-count observation that the likelihood
                    then treats as maximally confident. 5,000 drops 3.8% of the
                    stool cohort; 10,000 drops 8.6% and is still below its 25th
                    percentile.
    min_richness  : per-sample QC -- drop samples with fewer than this many
                    DETECTED taxa (again over all columns, pre-prevalence). 5% of
                    the cohort has <=3 genera; such rows are almost entirely
                    structural zeros and dominate the zero-inflation gate.
                    Overlaps ``min_depth`` but is not implied by it (high-depth
                    near-monocultures exist, e.g. antibiotic/ICU series).
    regions       : optional allowlist of sample_metadata ``region`` values.
    exclude_studies / min_study_samples : drop BioProjects from train + eval.
    max_samples   : optional random cap on #samples (memory / smoke runs).
    tree_mode     : "denovo" (RECOMMENDED) — prune the pre-built de-novo gg2 16S
                    tree (``experiments/build_hmc_denovo_tree.py`` →
                    ``assets/hmc_denovo_tree.nwk``, ``tree_path`` overrides) to the
                    selected taxa; a real sequence-derived phylogeny for HMC's
                    Greengenes2 16S data. "metaphlan" — prune the MetaPhlAn3
                    *species* tree to a genus topology by name (wrong phylogeny for
                    16S; kept for back-compat). "taxonomy" — build the tree from the
                    lineage strings (keeps all taxa, no sequences/Newick needed).
    tree_path     : Newick path — required for "metaphlan", optional override for
                    "denovo" (defaults to assets/hmc_denovo_tree.nwk).
    exact_taxa_filter : when True, calculate taxon prevalence over the exact final
                    sample set after the post-QC ``min_study_samples`` recut.  The
                    implementation retains per-project nonzero counts during pass
                    1, so this does not require another read of the count table.
    exclude_fully_unclassified_taxa : explicitly remove lineage columns whose
                    every rank is ``NA``.  Such a column has no phylogenetic
                    identity and cannot be represented in a sequence-derived
                    tree; legacy runs selected it by prevalence and then silently
                    dropped it during tree matching.
    require_all_tree_taxa : when True, fail if the selected cohort taxa are not all
                    represented in the supplied tree asset.  Regardless of this
                    setting, the returned tree is pruned and then checked to have
                    exactly the same leaf set as the returned count matrix.

    Returns the same dict shape as ``build_dataset``:
      dataset, left_mask, parent_mask, node_order, taxa, b_n, n_batches,
      K, n_nodes, metadata.
    """
    data_dir = Path(data_dir)
    table_path = data_dir / "taxonomic_table.csv.gz"

    # ── 1. metadata → keep-set of samples + their batch (BioProject) ───────────
    md = pd.read_csv(data_dir / "sample_metadata.tsv", sep="\t")
    proj = pd.read_csv(data_dir / "projects.csv")
    md["sample"] = md["project"].astype(str) + "_" + md["srr"].astype(str)

    if sample_type:
        keep_proj = _stool_projects(proj, sample_type)
        md = md[md["project"].isin(keep_proj)]
        print(f"[hmc] {sample_type!r} projects: {len(keep_proj)}  → {len(md)} samples")
    if sample_type_exclude:
        drop_proj = _sample_type_excluded(proj, sample_type_exclude)
        n_hit = md["project"].isin(drop_proj).groupby(md["project"]).any().sum()
        md = md[~md["project"].isin(drop_proj)]
        print(f"[hmc] mixed-site/non-in-vivo sample_type: dropped "
              f"{int(n_hit)} projects → {len(md)} samples")
    if regions:
        md = md[md["region"].isin(set(regions))]
        print(f"[hmc] region filter {regions} → {len(md)} samples")
    if exclude_studies:
        excl = set(exclude_studies)
        md = md[~md["project"].isin(excl)]
        print(f"[hmc] excluded {len(excl & set(proj['project']))} studies → {len(md)} samples")
    # NB: `min_study_samples` used to be applied HERE as well, on pre-QC counts.
    # It is now applied ONCE, after per-sample QC (see below), so the floor means
    # "this project contributes N usable samples" rather than "N samples before
    # anything was checked". The pre-QC pass only ever removed projects the
    # post-QC pass would remove too, so dropping it changes no cohort membership;
    # it only means the chunked sweep reads a few more rows.
    if max_samples and len(md) > max_samples:
        md = md.sample(n=max_samples, random_state=seed)
        print(f"[hmc] subsampled to {len(md)} samples")

    keep_proj_by_sample = dict(zip(md["sample"], md["project"]))
    keep_samples = set(keep_proj_by_sample)
    if len(keep_samples) < 10:
        raise ValueError(f"Only {len(keep_samples)} samples after filtering — check filters.")

    # ── 2. pass 1: per-sample QC + prevalence over the kept samples ─────────────
    # Both come out of the SAME chunked sweep: depth and richness are row-wise
    # functions of the chunk we are already holding, so QC costs no extra I/O and
    # the prevalence denominator is exactly the QC-PASSING set (a second pass, or
    # QC applied afterwards, would leave prevalence measured over rows that are
    # about to be deleted).
    # NOTE ON ORDER: `min_study_samples` above runs on PRE-QC counts, which is not
    # enough on its own -- MEASURED on the hmc_qc cohort, 11 projects that cleared
    # 100 pre-QC land under it afterwards and two COLLAPSE to 9 and 5 samples. A
    # 5-sample batch is a bad s_n level (the u->z conditioner learns per-level
    # context tokens from it), so the threshold is RE-APPLIED after QC below.
    # The residual inexactness is deliberate and small: prevalence is computed here
    # over the QC-passing set, before that re-cut removes a further ~0.7% of rows.
    # Making it exact would need a second full pass over the 168k x 4,680 table to
    # buy a <1% shift in the taxon-selection denominator.
    header = pd.read_csv(table_path, index_col=0, nrows=0)
    taxa_cols = [c for c in header.columns if c != "sample"]
    qc_on = min_depth > 0 or min_richness > 0
    nnz   = np.zeros(len(taxa_cols), dtype=np.int64)
    n_kept = 0
    # The original HMC loader computed prevalence just before the post-QC
    # min-study-size recut.  Keep per-project sufficient statistics when exact
    # filtering is requested, allowing us to remove now-thin projects from both
    # numerator and denominator without a third pass over the 4,680-column table.
    project_nnz = {} if exact_taxa_filter else None
    project_n_rows = {} if exact_taxa_filter else None
    qc_drop, n_low_depth, n_low_rich = set(), 0, 0
    for chunk in pd.read_csv(table_path, index_col=0, chunksize=chunksize):
        chunk = chunk[chunk["sample"].isin(keep_samples)]
        if chunk.empty:
            continue
        vals = chunk[taxa_cols].to_numpy()
        chunk_projects = (chunk["sample"].map(keep_proj_by_sample).to_numpy()
                          if exact_taxa_filter else None)
        if qc_on:
            # counted over ALL taxon columns: this is the raw sequencing depth /
            # observed richness of the sample, not of the K taxa selected below.
            depth = vals.sum(axis=1)
            rich  = (vals > 0).sum(axis=1)
            n_low_depth += int((depth < min_depth).sum())
            n_low_rich  += int((rich < min_richness).sum())
            ok = (depth >= min_depth) & (rich >= min_richness)
            if not ok.all():
                qc_drop.update(chunk.loc[~ok, "sample"].tolist())
                vals = vals[ok]
                if exact_taxa_filter:
                    chunk_projects = chunk_projects[ok]
            if not len(vals):
                continue
        nnz += (vals > 0).sum(axis=0)
        n_kept += len(vals)
        if exact_taxa_filter:
            if pd.isna(chunk_projects).any():
                raise RuntimeError("HMC sample-to-project mapping is incomplete.")
            for project in pd.unique(chunk_projects):
                rows = chunk_projects == project
                contribution = (vals[rows] > 0).sum(axis=0, dtype=np.int64)
                if project in project_nnz:
                    project_nnz[project] += contribution
                    project_n_rows[project] += int(rows.sum())
                else:
                    project_nnz[project] = contribution
                    project_n_rows[project] = int(rows.sum())
    if qc_on:
        keep_samples -= qc_drop
        keep_proj_by_sample = {s: p for s, p in keep_proj_by_sample.items()
                               if s in keep_samples}
        md = md[md["sample"].isin(keep_samples)]
        print(f"[hmc] QC depth≥{min_depth} richness≥{min_richness}: dropped "
              f"{len(qc_drop)} samples ({n_low_depth} low-depth, {n_low_rich} "
              f"low-richness, overlapping) → {len(keep_samples)} samples")
    # ── study-size floor: applied ONCE, on POST-QC counts ─────────────────────
    # Deliberately outside the `qc_on` branch so the floor still applies when no
    # per-sample QC is configured. Counting after QC makes the threshold mean
    # "usable samples this project contributes", which is the quantity that
    # matters for a batch level: the u->z conditioner learns per-level context
    # tokens, so a project reduced to a handful of rows by QC is a bad s_n level
    # however many rows it started with.
    if min_study_samples > 0 and keep_samples:
        vc = md["project"].value_counts()
        thin = set(vc[vc < min_study_samples].index)
        if thin:
            md = md[~md["project"].isin(thin)]
            keep_samples = set(md["sample"])
            keep_proj_by_sample = {s: p for s, p in keep_proj_by_sample.items()
                                   if s in keep_samples}
            print(f"[hmc] ≥{min_study_samples} samples/study (post-QC): dropped "
                  f"{len(thin)} thin projects → {len(keep_samples)} samples")
    if keep_samples:
        vc = md["project"].value_counts()
        print(f"[hmc] retained projects: {len(vc)}  "
              f"samples/project min={int(vc.min())} median={int(vc.median())}")
    if len(keep_samples) < 10:
        raise ValueError(
            f"Only {len(keep_samples)} samples survive filtering "
            f"(min_depth={min_depth}, min_richness={min_richness}, "
            f"min_study_samples={min_study_samples}).")
    if exact_taxa_filter:
        final_projects = set(md["project"])
        missing_projects = final_projects - set(project_nnz)
        if missing_projects:
            raise RuntimeError(
                "No taxonomic-table rows found for retained HMC projects: "
                f"{sorted(map(str, missing_projects))[:5]}")
        nnz = np.zeros(len(taxa_cols), dtype=np.int64)
        n_kept = 0
        for project in final_projects:
            nnz += project_nnz[project]
            n_kept += project_n_rows[project]
        if n_kept != len(keep_samples):
            raise RuntimeError(
                "HMC metadata/count-table mismatch under exact taxon filtering: "
                f"{len(keep_samples)} retained metadata rows versus {n_kept} count rows.")
        print(f"[hmc] exact post-QC prevalence scope: N={n_kept} samples across "
              f"{len(final_projects)} projects")
    prevalence = nnz / max(n_kept, 1)
    sel_mask = prevalence >= min_prevalence
    if exclude_fully_unclassified_taxa:
        fully_unclassified = np.asarray([
            all(not rank or rank.upper() == "NA" for rank in str(taxon).split("."))
            for taxon in taxa_cols
        ])
        n_excluded = int((sel_mask & fully_unclassified).sum())
        sel_mask &= ~fully_unclassified
        if n_excluded:
            print(f"[hmc] explicitly excluded {n_excluded} prevalence-passing "
                  "fully-unclassified taxon column(s)")
    taxa = [t for t, keep in zip(taxa_cols, sel_mask) if keep]
    if len(taxa) < 4:
        raise ValueError(f"Only {len(taxa)} taxa ≥ prevalence {min_prevalence}; lower the threshold.")
    print(f"[hmc] prevalence≥{min_prevalence}: K={len(taxa)} taxa "
          f"(of {len(taxa_cols)}), from N={n_kept} samples")

    # ── 3. pass 2: read only the selected taxa, aligned to kept samples ─────────
    rows, order = [], []
    for chunk in pd.read_csv(table_path, usecols=["sample"] + taxa, chunksize=chunksize):
        chunk = chunk[chunk["sample"].isin(keep_samples)]
        if chunk.empty:
            continue
        order.extend(chunk["sample"].tolist())
        rows.append(chunk[taxa].to_numpy(dtype=np.float32))
    counts_raw = np.concatenate(rows, axis=0)

    # ── 4. tree (cmd MetaPhlAn3 tree pruned to genera, or taxonomy from lineage)─
    if tree_mode == "metaphlan":
        if tree_path is None:
            raise ValueError("tree_mode='metaphlan' requires tree_path.")
        tree, matched = prune_tree_to_genera(tree_path, taxa)
        if matched != taxa:                       # keep only tree-matched genera
            idx        = [taxa.index(t) for t in matched]
            counts_raw = counts_raw[:, idx]
            taxa       = matched
        print(f"[hmc] MetaPhlAn3 tree (genus): kept K={len(taxa)} of selected genera")
    elif tree_mode == "denovo":
        denovo_path = tree_path or "assets/hmc_denovo_tree.nwk"
        requested_taxa = list(taxa)
        tree, matched = load_denovo_tree(denovo_path, taxa)
        if require_all_tree_taxa and matched != requested_taxa:
            missing = [t for t in requested_taxa if t not in set(matched)]
            raise ValueError(
                f"The HMC tree asset is missing {len(missing)} taxa selected from "
                f"the final QC cohort: {missing[:5]}. Rebuild the asset at a lower "
                "coverage threshold before running this experiment.")
        if matched != taxa:                       # keep only tree-matched taxa
            idx        = [taxa.index(t) for t in matched]
            counts_raw = counts_raw[:, idx]
            taxa       = matched
        print(f"[hmc] de-novo gg2 tree: kept K={len(taxa)} taxa")
    elif tree_mode == "taxonomy":
        tree = build_taxonomy_tree(taxa)
    else:
        raise ValueError(
            f"unknown tree_mode {tree_mode!r} ('metaphlan', 'denovo', or 'taxonomy')")

    # Hard invariant: no broad-tree tips can leak into the model, and no count
    # column can lack a corresponding leaf.  Tree construction/pruning may
    # reorder leaves, so compare sets while separately rejecting duplicates.
    tree_tips = [leaf.name for leaf in tree.get_leaves()]
    if (len(tree_tips) != len(set(tree_tips))
            or len(tree_tips) != len(taxa)
            or set(tree_tips) != set(taxa)):
        extras = sorted(set(tree_tips) - set(taxa))
        missing = sorted(set(taxa) - set(tree_tips))
        raise RuntimeError(
            "Pruned HMC tree/count-matrix taxon mismatch: "
            f"tree={len(tree_tips)} tips, data={len(taxa)} taxa, "
            f"extra_tips={extras[:5]}, missing_tips={missing[:5]}.")
    print(f"[hmc] tree/data leaf-set check: exact match ({len(taxa)} taxa)")

    # drop samples with no reads in the retained taxa (renormalise after any drop)
    row_tot = counts_raw.sum(axis=1)
    nz      = row_tot > 0
    if not nz.all():
        print(f"[hmc] dropping {int((~nz).sum())} samples with no reads in retained taxa")
        counts_raw = counts_raw[nz]
        order      = [s for s, keep in zip(order, nz) if keep]
    props_np = counts_raw / counts_raw.sum(axis=1, keepdims=True)

    left_mask, parent_mask, node_order, node_branch_length = build_transform_matrices(tree, taxa)

    # conditioning covariate (MrVI s_n): batch_col is a metadata column (default
    # 'project'/BioProject) or a list of columns to concatenate.
    cols = [batch_col] if isinstance(batch_col, str) else list(batch_col)
    cols = [c for c in cols if c in md.columns] or ["project"]
    md_b = md.set_index("sample")
    lab  = md_b[cols[0]].fillna("unknown").astype(str)
    for c in cols[1:]:
        lab = lab + "|" + md_b[c].fillna("unknown").astype(str)
    sample_to_label = lab.to_dict()
    batch_label = pd.Series([sample_to_label[s] for s in order])
    b_codes     = pd.Categorical(batch_label)
    b_n         = torch.from_numpy(b_codes.codes.astype(np.int64))
    n_batches   = len(b_codes.categories)
    print(f"[hmc] conditioning covariate (s_n) = {cols}: {n_batches} levels")

    # ── 5. counts ─────────────────────────────────────────────────────────────
    # HMC's taxonomic_table ships REAL per-sample read counts, so unlike the cMD
    # loader (which only ever sees MetaPhlAn relative abundances and must invent
    # a depth) the observed depth is directly available. ``count_depth="observed"``
    # uses those counts as-is; a numeric ``count_depth`` keeps the legacy
    # behaviour of renormalising and resampling every row to that fixed depth,
    # which discards the real sequencing effort.
    torch.manual_seed(seed)
    props = torch.from_numpy(props_np)
    observed_depth = str(count_depth).lower() == "observed"
    if observed_depth:
        counts  = torch.from_numpy(counts_raw).float()
        depth_n = counts.sum(-1)
        if float(rarefy_frac) != 1.0:
            # Rarefy by RESAMPLING the row's composition at the reduced depth,
            # rather than scaling the observed integers: the counts have to stay
            # integers drawn from that row's own proportions for the likelihood
            # to mean anything.
            depth_n = rarefy_depth(depth_n, rarefy_frac, min_rarefied_depth,
                                   rarefy_soft_floor, rarefy_soft_power)
            counts  = sample_counts(props, depth=depth_n)
    else:
        counts  = sample_counts(props, depth=count_depth)
        depth_n = None
    dataset = TreeVAEDataset(counts, props, b_n)
    batch_taxon_present = _batch_taxon_present(props, b_n, int(n_batches))
    batch_taxon_prev    = _batch_taxon_prevalence(props, b_n, int(n_batches))
    # Generation has no real row to reuse, so it bootstraps a depth from the
    # target batch's own observed depths -- same convention as the cMD n_reads
    # path. Only meaningful when the depths are real.
    if observed_depth:
        batch_depth_pool, batch_depth_pool_n = _batch_depth_pool(
            depth_n, b_n, int(n_batches))
    else:
        batch_depth_pool, batch_depth_pool_n = None, None

    K       = len(taxa)
    n_nodes = left_mask.shape[0]
    print(f"[hmc] N={len(dataset)}  K={K} taxa  n_nodes={n_nodes}  "
          f"batches={n_batches}  "
          f"depth={'observed (real per-sample counts)' if observed_depth else count_depth}")

    metadata = md.set_index("sample").reindex(order)
    # batch_idx / batch_label so the eval scripts show readable BioProject labels
    metadata["batch_idx"]   = b_n.numpy()
    metadata["batch_label"] = batch_label.values
    return dict(
        dataset     = dataset,
        left_mask   = left_mask,
        parent_mask = parent_mask,
        node_order  = node_order,
        node_branch_length = node_branch_length,
        # computed above but previously NOT returned, which silently turned
        # zi_mode="batch_wide"/"batch_binom" into no-ops on this loader (the
        # models fall back to an all-ones table when the key is absent).
        batch_taxon_present = batch_taxon_present,
        batch_taxon_prev    = batch_taxon_prev,
        batch_depth_pool    = batch_depth_pool,
        batch_depth_pool_n  = batch_depth_pool_n,
        taxa        = taxa,
        b_n         = b_n,
        subj_n      = None,   # HMC has no per-sample subject id → each its own
                              # subject (sample_mode="moe" degrades to i.i.d.)
        n_subjects  = len(dataset),
        n_batches   = int(n_batches),
        K           = K,
        n_nodes     = n_nodes,
        metadata    = metadata,
    )
