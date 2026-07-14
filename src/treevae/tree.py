"""
treevae/tree.py — Phylogenetic tree-ratio utilities for the TreeRatioVAE.

The tree-ratio transform decomposes a sample's counts via a sequence of binomial
splits down a strictly-binary phylogenetic tree (Logistic-Tree Normal, arXiv
2106.15051): each interior node A carries a log-odds ψ(A) = log θ(A)/(1−θ(A))
where θ(A) is the fraction of the parent's counts going to the left child.

Handles:
  - Loading and pruning the MetaPhlAn3 Newick tree to dataset taxa
  - Building the (n_nodes × K) transform matrices for the binomial decomposition
  - Forward likelihood:  ltn_log_likelihood (binomial at each interior node)
  - Inverse transform:   tree_ratio_to_proportions (ψ → leaf relative abundances)
  - Count sampling:      sample_counts (rel-abundance → integer counts, TaxaPLN)
"""

from __future__ import annotations

import logging
import re
from collections import deque, defaultdict
from pathlib import Path
from typing import Optional

import numpy as np

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # tree parsing/rendering can run in model-free deployments
    torch = None
    F = None

try:
    import sys as _sys
    if _sys.version_info >= (3, 13):
        # cgi was removed in Python 3.13; ete3 3.1.x imports it in its web
        # plugin, which we never use. Inject a minimal stub so ete3 loads.
        import types as _types
        _cgi = _types.ModuleType("cgi")
        _cgi.FieldStorage = object
        _sys.modules.setdefault("cgi", _cgi)
    import ete3
except ImportError:
    raise ImportError(
        "ete3 is required for phylogenetic tree handling. "
        "Install with: pip install ete3"
    )

log = logging.getLogger(__name__)


def _require_torch() -> None:
    if torch is None or F is None:
        raise ImportError(
            "torch is required for tree-ratio tensor utilities. "
            "Install torch to train/evaluate models."
        )


# ── Name conversion ───────────────────────────────────────────────────────────

def _tip_to_dataset_key(tip_name: str) -> Optional[str]:
    """
    Convert a tree tip label to a curatedMetagenomicData column name.

    Handles two formats:
      MetaPhlAn3 full-path:
        'k__Bacteria|p__Firmicutes|...|s__Faecalibacterium_prausnitzii'
        → 'species:Faecalibacterium prausnitzii'

      Taxonomy binary tree (taxonomy.parquet → taxonomy_binary_tree.nwk):
        'species:Faecalibacterium prausnitzii'  (exact taxon_id, preserved by quoting)
        → 'species:Faecalibacterium prausnitzii'

    Returns None if neither format matches.
    """
    if "|" in tip_name:
        for part in reversed(tip_name.split("|")):
            if part.startswith("s__"):
                return "species:" + part[3:].replace("_", " ")
        return None
    if tip_name.startswith("species:"):
        return tip_name
    return None


# ── Synonym reconciliation (taxonomic renames) ───────────────────────────────
#
# The MetaPhlAn3 tree tips carry the species names of the MetaPhlAn3 version that
# built it, while curatedMetagenomicData uses current NCBI names.  Many prevalent
# taxa therefore fail an exact match purely due to renames, e.g.
#   tree 's__Bacteroides_vulgatus'  ↔  data 'species:Phocaeicola vulgatus'
#   tree 's__Eubacterium_rectale'   ↔  data 'species:[Eubacterium] rectale'
# build_synonym_map recovers these by (1) bracket/"Candidatus"-normalised full
# name and (2) a unique species-epithet match (genus rename).  Only 1:1 matches
# are accepted to avoid mis-assignment.  Genuine MAG clusters ('… sp. CAG:…')
# have no tip and remain unmatched.

def _norm_species(key: str) -> str:
    s = key.replace("species:", "").lower()
    s = s.replace("[", "").replace("]", "").replace("candidatus ", "")
    return re.sub(r"\s+", " ", s).strip()


def _epithet(key: str) -> str:
    toks = _norm_species(key).split()
    return toks[-1] if toks else ""


# Gendered terminal morphemes of Latin species epithets.  An *adjectival* epithet
# changes its ending to agree with the grammatical gender of its genus, so the
# same species reads e.g. 'clostridioforme' under a neuter genus and
# 'clostridioformis' under a masc./fem. one.  Stripping the ending to a common
# stem lets such renames match.  Two-char endings are tried before one-char ones;
# genitive endings (-ii / -i, "named after person X") are deliberately NOT here
# because they do not vary with gender.
_GENDER_SUFFIXES = ("us", "um", "is", "os", "on", "er", "a", "e")


def _gender_stem(epithet: str) -> str:
    """Canonical stem of an epithet, with any gendered terminal morpheme removed.

    ``clostridioforme``/``clostridioformis`` → ``clostridioform``;
    ``odontolyticus``/``odontolytica`` → ``odontolytic``.  Only strips when the
    surviving stem is ≥4 chars, so short names are left intact.
    """
    for suf in _GENDER_SUFFIXES:
        if epithet.endswith(suf) and len(epithet) - len(suf) >= 4:
            return epithet[:-len(suf)]
    return epithet


def _is_binomial(key: str) -> bool:
    """True for a proper 'Genus species' name, False for MAG/unnamed clusters.

    Excludes metagenome-assembled pseudo-species ('… sp. CAG:241',
    'Firmicutes bacterium CAG:83', '… sp.') which have no binomial epithet and
    therefore cannot correspond to a named MetaPhlAn3 tip.
    """
    n = _norm_species(key)
    toks = n.split()
    if len(toks) < 2:
        return False
    if "cag:" in n or " sp." in key.lower() or n.endswith(" sp"):
        return False
    return toks[1] not in ("bacterium", "sp.", "sp", "oral", "endosymbiont")


def build_synonym_map(tree_keys: list, data_taxa: list,
                      tree_family: Optional[dict] = None,
                      data_family: Optional[dict] = None) -> dict:
    """
    Map tree-tip dataset keys (old names) → current data keys for renamed species.

    Returns {old_tree_key: data_key}.  Only data taxa with no exact tree match are
    considered, and only unambiguous (1:1) matches are kept.

    If ``tree_family`` ({tree_key: family}) and ``data_family`` ({data_key:
    family}) are both supplied, a third stage recovers genus *reclassifications*
    whose epithet stayed the same up to a Latin gender ending (e.g.
    ``Lactobacillus plantarum`` → ``Lactiplantibacillus plantarum``,
    ``Clostridium clostridioforme`` → ``Enterocloster clostridioformis``).  That
    stage is **family-guarded**: a match is accepted only when the data taxon and
    the candidate tip share a family and are 1:1 within (gender-stem, family).
    The family constraint is essential — a shared epithet alone is coincidence
    (``Staphylococcus aureus`` vs ``Agromyces aureus``), not synonymy.
    """
    tree_set, data_set = set(tree_keys), set(data_taxa)
    unmatched = [t for t in data_taxa if t not in tree_set]

    tree_by_norm: dict = defaultdict(list)
    tree_by_epi:  dict = defaultdict(list)
    for tk in tree_keys:
        tree_by_norm[_norm_species(tk)].append(tk)
        tree_by_epi[_epithet(tk)].append(tk)
    data_by_epi: dict = defaultdict(list)
    for dk in data_taxa:
        data_by_epi[_epithet(dk)].append(dk)

    syn: dict = {}
    used: set = set()

    # 1) bracket / "Candidatus"-normalised full-name match
    for dk in unmatched:
        cands = [tk for tk in tree_by_norm.get(_norm_species(dk), [])
                 if tk not in data_set and tk not in used]
        if len(cands) == 1:
            syn[cands[0]] = dk
            used.add(cands[0])

    # 2) unique species-epithet match (genus rename), 1:1 on both sides
    recovered = set(syn.values())
    for dk in unmatched:
        if dk in recovered:
            continue
        e = _epithet(dk)
        if len(data_by_epi[e]) != 1:
            continue
        cands = [tk for tk in tree_by_epi.get(e, [])
                 if tk not in data_set and tk not in used]
        if len(cands) == 1:
            syn[cands[0]] = dk
            used.add(cands[0])

    n_stage12 = len(syn)

    # 3) family-guarded, gender-aware reclassification match (optional).
    #    Keyed on (gender-stem, family); 1:1 within that key on both sides.  This
    #    recovers renames stage 2 rejects because the epithet is shared across
    #    several genera (disambiguated by family) and/or its gender ending changed.
    if tree_family and data_family:
        recovered = set(syn.values())
        still = [d for d in unmatched
                 if d not in recovered and _is_binomial(d) and data_family.get(d)]
        free = [tk for tk in tree_keys if tk not in data_set and tk not in used]

        tree_gf: dict = defaultdict(list)
        for tk in free:
            tree_gf[(_gender_stem(_epithet(tk)), tree_family.get(tk, ""))].append(tk)
        data_gf: dict = defaultdict(list)
        for d in still:
            data_gf[(_gender_stem(_epithet(d)), data_family[d])].append(d)

        for d in sorted(still):
            gkey = (_gender_stem(_epithet(d)), data_family[d])
            if len(data_gf.get(gkey, [])) != 1:
                continue
            cands = [tk for tk in tree_gf.get(gkey, []) if tk not in used]
            if len(cands) == 1:
                syn[cands[0]] = d
                used.add(cands[0])

    log.info(f"Synonym map: recovered {len(syn)} renamed taxa "
             f"(stages 1–2: {n_stage12}; family-guarded stage 3: "
             f"{len(syn) - n_stage12}; {len(unmatched)} had no exact tree match).")
    return syn


# ── Balanced binary tree (no Newick file needed) ─────────────────────────────

def build_balanced_tree(taxa_names: list):
    """
    Build a balanced binary tree over taxa_names in O(K log K).
    Leaves are sorted alphabetically so the result is deterministic.
    Interior nodes are unnamed; build_transform_matrices handles that.
    """
    def _rec(names):
        if len(names) == 1:
            t = ete3.Tree()
            t.name = names[0]
            return t
        mid = len(names) // 2
        t = ete3.Tree()
        t.add_child(_rec(names[:mid]))
        t.add_child(_rec(names[mid:]))
        return t

    sorted_names = sorted(taxa_names)
    tree = _rec(sorted_names)
    log.info(f"Built balanced binary tree: {len(taxa_names)} leaves, "
             f"{len(taxa_names) - 1} interior nodes.")
    return tree


# ── Taxonomy tree from lineage strings (no Newick file needed) ───────────────

def build_taxonomy_tree(taxa_names: list, sep: str = "."):
    """
    Build a strictly-binary tree from period-separated taxonomic lineage strings.

    Each taxon name is a full lineage, e.g.
        'Bacteria.Bacillota.Clostridia.Eubacteriales.Lachnospiraceae.Blautia'
    Internal nodes are the shared lineage prefixes; the leaf for each taxon is the
    full lineage string (so ``leaf.name == taxa_names[j]`` and
    ``build_transform_matrices`` matches columns directly).  Used for the Human
    Microbiome Compendium (16S), which ships a genus-level taxonomy rather than a
    species Newick tree.

    Handles three irregularities of real taxonomies:
      - **variable depth** (ranks differ between taxa) — a leaf is attached for
        every taxon regardless of depth;
      - **prefix collisions** (one taxon's lineage is a prefix of another's) — the
        leaf is always added as an explicit child, never reused as an internal node;
      - **unary chains** — single-child internal nodes are collapsed so the tree is
        a proper binary tree (K leaves → K−1 interior nodes after binarisation).

    Returns an ``ete3.Tree`` ready for ``resolve_polytomy`` /
    ``build_transform_matrices``.
    """
    root = ete3.Tree()
    root.name = "root"
    internal: dict = {"": root}
    for taxon in taxa_names:
        prefix = ""
        parent = root
        for rank in taxon.split(sep):
            prefix = f"{prefix}{sep}{rank}" if prefix else rank
            node = internal.get(prefix)
            if node is None:
                node = parent.add_child(name=prefix)
                internal[prefix] = node
            parent = node
        parent.add_child(name=taxon)          # explicit leaf (prefix-collision safe)

    # Collapse unary, non-root internal nodes (delete() reattaches the child).
    changed = True
    while changed:
        changed = False
        for n in list(root.traverse()):
            if (not n.is_leaf()) and (not n.is_root()) and len(n.children) == 1:
                n.delete()
                changed = True
    while len(root.children) == 1:            # peel a unary root chain
        root = root.children[0]
        root.up = None

    # Binarise: resolve_polytomy adds zero-length splits so every interior node
    # has exactly 2 children (LTN needs exactly K-1 interior nodes).
    root.resolve_polytomy(recursive=True)

    K = len(taxa_names)
    n_leaves   = len(root.get_leaves())
    n_interior = sum(1 for n in root.traverse() if not n.is_leaf())
    if n_leaves != K:
        raise RuntimeError(
            f"Taxonomy tree has {n_leaves} leaves for {K} taxa — duplicate or "
            "malformed lineage strings.")
    if n_interior != K - 1:
        raise RuntimeError(
            f"Taxonomy tree is not strictly binary: {n_interior} interior nodes "
            f"for {K} leaves (expected {K - 1}).")
    log.info(f"Built taxonomy tree: {K} leaves, {n_interior} interior nodes.")
    return root


# ── Genus-level pruning of the MetaPhlAn3 species tree (for HMC) ──────────────

def _tip_genus(tip_name: str) -> Optional[str]:
    """Lower-cased genus of a MetaPhlAn3 species tip ('…|s__Genus_species' → 'genus')."""
    for part in reversed(tip_name.split("|")):
        if part.startswith("s__"):
            sp = part[3:]
            return sp.split("_")[0].lower() if sp else None
    return None


def _lineage_genus(taxon: str, sep: str = ".") -> Optional[str]:
    """Lower-cased genus of an HMC lineage string (last non-'NA' rank)."""
    toks = [t for t in taxon.split(sep) if t and t != "NA"]
    return toks[-1].lower() if toks else None


def prune_tree_to_genera(nwk_path: str, taxa_names: list) -> tuple:
    """
    Prune the MetaPhlAn3 *species* tree to a *genus*-level tree over HMC taxa.

    The Human Microbiome Compendium is genus-level, so each requested taxon
    (a lineage string, e.g. '…Lachnospiraceae.Blautia') is matched to the tree by
    its **genus** rather than an exact species key.  One representative species tip
    per matched genus is kept and relabelled to the HMC lineage string, giving a
    genus-resolution topology derived from the real MetaPhlAn3 phylogeny — the same
    pruning/binarisation path as ``load_and_prune_tree``, just matched at genus.

    Genera absent from the tree are dropped; if two requested taxa share a genus,
    the first (by ``taxa_names`` order) is kept.

    Returns ``(pruned_tree, matched_taxa)`` — ``matched_taxa`` is the subset of
    ``taxa_names`` kept, in their original order (caller realigns count columns).
    """
    tree = ete3.Tree(str(nwk_path), format=1)

    genus_to_tip: dict[str, str] = {}
    for leaf in tree.get_leaves():
        g = _tip_genus(leaf.name)
        if g is not None:
            genus_to_tip.setdefault(g, leaf.name)           # first tip per genus

    matched, tips_to_keep, seen = [], [], set()
    for taxon in taxa_names:
        g = _lineage_genus(taxon)
        if g is not None and g in genus_to_tip and g not in seen:
            seen.add(g)
            matched.append(taxon)
            tips_to_keep.append(genus_to_tip[g])

    if len(matched) < 4:
        raise ValueError(
            f"Only {len(matched)} HMC genera matched the MetaPhlAn3 tree (need ≥ 4). "
            "Lower min_prevalence or use the 'taxonomy' tree mode.")

    log.info(f"Matched {len(matched)}/{len(taxa_names)} HMC genera to tree tips; "
             f"pruning to {len(tips_to_keep)} tips (this may take ~30s)…")
    tip_to_taxon = dict(zip(tips_to_keep, matched))
    tree.prune(tips_to_keep, preserve_branch_length=False)
    for leaf in tree.get_leaves():                            # relabel to HMC keys
        if leaf.name in tip_to_taxon:
            leaf.name = tip_to_taxon[leaf.name]

    tree.resolve_polytomy(recursive=True)
    K = len(matched)
    n_interior = sum(1 for n in tree.traverse() if not n.is_leaf())
    if n_interior != K - 1:
        raise RuntimeError(
            f"Genus tree not strictly binary: {n_interior} interior nodes for "
            f"{K} leaves (expected {K - 1}).")
    log.info(f"Genus tree verified: {K} leaves, {n_interior} interior nodes.")
    return tree, matched


# ── Tree tip lookup (no pruning) ─────────────────────────────────────────────

def get_tree_taxa(nwk_path: str, synonyms: Optional[dict] = None) -> list:
    """
    Return all dataset-format taxon keys present in the Newick tree, without
    pruning.  If ``synonyms`` ({old_tree_key: data_key}) is given, renamed tips
    are reported under their current data key.
    """
    syn  = synonyms or {}
    tree = ete3.Tree(str(nwk_path), format=1)
    keys = []
    for leaf in tree.get_leaves():
        key = _tip_to_dataset_key(leaf.name)
        if key is not None:
            keys.append(syn.get(key, key))
    log.info(f"Tree contains {len(keys)} species-level tips.")
    return keys


def tree_tip_families(nwk_path) -> dict:
    """Return {dataset_key: family} for every species tip in a MetaPhlAn3 tree.

    The family is parsed from the tip's lineage (``…|f__Family|…``).  Used by
    ``build_synonym_map``'s family-guarded stage to disambiguate genus renames.
    Returns ``{}`` for trees without lineage-encoded tips.
    """
    tree = ete3.Tree(str(nwk_path), format=1)
    fam: dict = {}
    for leaf in tree.get_leaves():
        key = _tip_to_dataset_key(leaf.name)
        if key is None or "|" not in leaf.name:
            continue
        for part in leaf.name.split("|"):
            if part.startswith("f__"):
                fam[key] = part[3:].replace("_", " ")
                break
    return fam


# ── Taxonomy binary tree (from taxonomy.parquet) ─────────────────────────────

def load_taxonomy_tree(nwk_path: str, taxa_path: str) -> tuple:
    """
    Load a pre-built binary tree generated from taxonomy.parquet.

    Leaves are labelled with integer IDs (T0001, T0002, …) to avoid
    Newick special-character conflicts.  A companion taxa file maps each
    ID to the original taxon_id string (one per line, tab-separated:
    ``T0001\\tspecies:Genus species``).

    Returns
    -------
    (tree, matched_taxa)  — same interface as load_and_prune_tree
    """
    id_to_taxon = {}
    with open(taxa_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            tid, taxon = line.split("\t", 1)
            id_to_taxon[tid] = taxon

    nwk_text = Path(nwk_path).read_text()
    tree = ete3.Tree(nwk_text, format=1)

    for leaf in tree.get_leaves():
        if leaf.name in id_to_taxon:
            leaf.name = id_to_taxon[leaf.name]

    matched = [taxon for taxon in id_to_taxon.values()
               if any(l.name == taxon for l in tree.get_leaves())]
    log.info(f"Taxonomy tree: {len(matched)} leaves loaded from {nwk_path}")
    return tree, matched


# ── Tree loading and pruning ──────────────────────────────────────────────────

def _build_ds_key_to_tip(tree, synonyms: Optional[dict] = None) -> dict:
    """{dataset_key: tip_name} for every species tip in an already-loaded tree,
    with synonym reconciliation applied (renamed tips are keyed under their
    current data name). Shared by load_and_prune_tree and build_rank_levels."""
    syn: dict = synonyms or {}
    out: dict = {}
    for leaf in tree.get_leaves():
        base = _tip_to_dataset_key(leaf.name)
        if base is not None:
            out[syn.get(base, base)] = leaf.name
    return out


def load_and_prune_tree(
    nwk_path: str,
    taxa_names: list,
    synonyms: Optional[dict] = None,
) -> tuple:
    """
    Load the MetaPhlAn3 Newick tree and prune it to the given dataset taxa.

    Parameters
    ----------
    nwk_path   : path to the .nwk Newick file
    taxa_names : list of dataset column names (format 'species:Genus species')
    synonyms   : optional {old_tree_key: data_key} from build_synonym_map, so that
                 renamed species match.  Kept leaves are relabelled to the current
                 data key, so downstream transform-matrix building uses taxa_names.

    Returns
    -------
    (pruned_tree, matched_taxa)
      pruned_tree  : ete3.Tree — strictly binary tree pruned to matched taxa
      matched_taxa : list[str] — subset of taxa_names found in the tree,
                     in the same order as taxa_names (for reproducibility)
    """
    syn  = synonyms or {}
    tree = ete3.Tree(str(nwk_path), format=1)
    ds_key_to_tip = _build_ds_key_to_tip(tree, syn)

    # Intersect requested taxa with tree tips (preserve order of taxa_names)
    matched = [t for t in taxa_names if t in ds_key_to_tip]
    missing = [t for t in taxa_names if t not in ds_key_to_tip]

    if missing:
        log.warning(
            f"{len(missing)} taxa not found in tree and will be dropped: "
            f"{missing[:5]}{'...' if len(missing) > 5 else ''}"
        )
    if len(matched) < 4:
        raise ValueError(
            f"Only {len(matched)} taxa matched the tree (need ≥ 4). "
            "Check that taxa names use the 'species:Genus species' format."
        )

    log.info(f"Matched {len(matched)}/{len(taxa_names)} taxa to tree tips.")

    # Prune tree to matched tips.
    # preserve_branch_length=False is dramatically faster on large trees
    # (MetaPhlAn3 has ~99k tips); branch lengths are unused by LTN.
    tips_to_keep = [ds_key_to_tip[t] for t in matched]
    log.info(f"Pruning tree to {len(tips_to_keep)} tips (this may take ~30s)…")
    tree.prune(tips_to_keep, preserve_branch_length=False)
    log.info("Pruning done.")

    # Relabel kept leaves to current data keys so build_transform_matrices and
    # downstream code use taxa_names directly (handles synonym-recovered tips).
    tip_to_ds_key = {tip: key for key, tip in ds_key_to_tip.items()}
    for leaf in tree.get_leaves():
        if leaf.name in tip_to_ds_key:
            leaf.name = tip_to_ds_key[leaf.name]

    # Resolve any polytomies so every interior node has exactly 2 children.
    # ete3.resolve_polytomy adds zero-length branches to make the tree strictly
    # binary — required because LTN needs exactly K-1 interior nodes.
    n_before = sum(1 for n in tree.traverse() if not n.is_leaf())
    tree.resolve_polytomy(recursive=True)
    n_after  = sum(1 for n in tree.traverse() if not n.is_leaf())
    if n_after != n_before:
        log.info(f"resolve_polytomy added {n_after - n_before} interior nodes "
                 f"({n_before} → {n_after}) to binarise {len(matched)}-leaf tree.")

    # Validate: binary tree must have exactly K-1 interior nodes
    K = len(matched)
    n_interior = sum(1 for n in tree.traverse() if not n.is_leaf())
    if n_interior != K - 1:
        raise RuntimeError(
            f"Tree is not strictly binary after resolve_polytomy: "
            f"{n_interior} interior nodes for {K} leaves (expected {K - 1}). "
            "Check that the Newick file and ete3 version are compatible."
        )
    log.info(f"Binary tree verified: {K} leaves, {n_interior} interior nodes.")

    return tree, matched


# ── Transform matrices ────────────────────────────────────────────────────────

def build_transform_matrices(
    tree,
    taxa_names: list,
) -> tuple:
    """
    Build the (n_nodes, K) binary transform matrices for the LTN decomposition.

    Interior nodes are ordered BFS (level-order) from root.  Column j
    corresponds to taxa_names[j].

    Parameters
    ----------
    tree       : ete3.Tree, pruned and binary
    taxa_names : list[str] of length K — defines column ordering

    Returns
    -------
    left_mask   : float32 Tensor (n_nodes, K)
                  left_mask[i, j] = 1 iff leaf j is in the LEFT subtree of node i
    parent_mask : float32 Tensor (n_nodes, K)
                  parent_mask[i, j] = 1 iff leaf j is anywhere in the subtree of node i
    node_order  : list[str] of length n_nodes — interior node labels (BFS order)
    """
    _require_torch()
    K = len(taxa_names)
    taxon_idx = {name: i for i, name in enumerate(taxa_names)}

    # Map tree tip name → column index via the dataset key
    tip_to_col: dict[str, int] = {}
    for leaf in tree.get_leaves():
        # Try MetaPhlAn3 pipe-delimited format first; fall back to direct name
        # (used when the tree was built with build_balanced_tree).
        key = _tip_to_dataset_key(leaf.name) or leaf.name
        if key in taxon_idx:
            tip_to_col[leaf.name] = taxon_idx[key]

    # Collect interior nodes in BFS order
    interior_nodes = []
    queue: deque = deque([tree])
    while queue:
        node = queue.popleft()
        if not node.is_leaf():
            interior_nodes.append(node)
            for child in node.children:
                queue.append(child)

    n_nodes = len(interior_nodes)
    left_mask_np   = np.zeros((n_nodes, K), dtype=np.float32)
    parent_mask_np = np.zeros((n_nodes, K), dtype=np.float32)
    node_order: list[str] = []

    for i, node in enumerate(interior_nodes):
        label = node.name if node.name else f"node_{i}"
        node_order.append(label)

        left_child = node.children[0]

        for leaf in node.get_leaves():
            col = tip_to_col.get(leaf.name)
            if col is not None:
                parent_mask_np[i, col] = 1.0

        for leaf in left_child.get_leaves():
            col = tip_to_col.get(leaf.name)
            if col is not None:
                left_mask_np[i, col] = 1.0

    log.info(f"Built transform matrices: {n_nodes} interior nodes × {K} taxa.")
    return (
        torch.from_numpy(left_mask_np),
        torch.from_numpy(parent_mask_np),
        node_order,
    )


# ── LTN log-likelihood ────────────────────────────────────────────────────────

def ltn_log_likelihood(
    x_abs:       torch.Tensor,  # (B, K)  absolute counts (float)
    psi:         torch.Tensor,  # (B, n_nodes)  log-odds at each interior node
    left_mask:   torch.Tensor,  # (n_nodes, K)
    parent_mask: torch.Tensor,  # (n_nodes, K)
) -> torch.Tensor:              # (B,)
    """
    Multinomial log-likelihood, decomposed as a SUM of per-node binomials.

      log p(x | ψ) = Σ_A [ y_left(A)·log σ(ψ(A)) + y_right(A)·log σ(−ψ(A)) ]

    The tree-ratio transform is an EXACT reparameterization of the multinomial, so
    this sum equals the flat Multinomial NLL (−Σ_k x_k·log p_k, model.py FlatVAE) of
    the tree-implied proportions — the two are the same likelihood, and this is the
    correct training objective. Nodes where y_parent(A) = 0 (no counts in that
    subtree) contribute zero; the log C(n,k) term is omitted (constant w.r.t. ψ).

    NB: previously this DIVIDED the sum by the per-sample active-node count (a
    per-node *average*), which made the LTN recon ~40–130× too weak relative to the
    KL (effective β ~40× too strong) — the decoder was over-regularized toward
    uniform proportions, so it produced too few near-zero taxa and the multinomial
    count draw under-generated zeros (richness ~2× real), which the zero-inflation
    gate then papered over. Restored to the exact multinomial (sum) so gate-free
    LTN can learn sparsity on its own. (betabinom_tree_loglik / multinomial_level_
    loglik still use the old averaging convention — same latent bug, out of scope
    here.)
    """
    _require_torch()
    y_left   = x_abs @ left_mask.t()           # (B, n_nodes)
    y_parent = x_abs @ parent_mask.t()         # (B, n_nodes)
    y_right  = y_parent - y_left

    log_lik_nodes = y_left * F.logsigmoid(psi) + y_right * F.logsigmoid(-psi)

    # Zero out silent nodes (no counts → no signal, avoid NaN from 0 * -inf)
    active = (y_parent > 0).float()
    return (log_lik_nodes * active).sum(dim=-1)  # (B,) — exact multinomial log-lik


# ── Inverse tree-ratio transform (generation) ─────────────────────────────────

def empirical_psi(
    x_abs:       torch.Tensor,  # (B, K)  absolute counts (float)
    left_mask:   torch.Tensor,  # (n_nodes, K)
    parent_mask: torch.Tensor,  # (n_nodes, K)
    smooth:      float = 0.5,
) -> torch.Tensor:              # (B, n_nodes)
    """
    Observed log-odds ψ̂(A) per interior node from a sample's counts.

      θ̂(A) = (y_left(A) + s) / (y_parent(A) + 2s),   ψ̂(A) = logit θ̂(A)

    The add-``smooth`` (Krichevsky–Trofimov style) keeps ψ̂ finite when a node's
    counts are all-left, all-right, or zero.  Used as the encoder input feature.
    """
    _require_torch()
    y_left   = x_abs @ left_mask.t()                  # (B, n_nodes)
    y_parent = x_abs @ parent_mask.t()                # (B, n_nodes)
    theta    = (y_left + smooth) / (y_parent + 2.0 * smooth)
    return torch.logit(theta.clamp(1e-6, 1.0 - 1e-6))


def tree_ratio_to_proportions(
    psi:         torch.Tensor,  # (B, n_nodes)  log-odds at each interior node
    left_mask:   torch.Tensor,  # (n_nodes, K)
    parent_mask: torch.Tensor,  # (n_nodes, K)
) -> torch.Tensor:              # (B, K)
    """
    Inverse tree-ratio transform: map node log-odds ψ to leaf relative abundances.

    For leaf j the proportion is the product of branch probabilities along the
    root→leaf path:

      log p(j) = Σ_A  [ 1{j∈left(A)}·log σ(ψ_A) + 1{j∈right(A)}·log σ(−ψ_A) ]

    Only nodes whose subtree contains leaf j contribute (parent_mask[A,j]=1), and
    right-membership = parent_mask − left_mask.  The result is a proper simplex
    vector per row (sums to 1 by construction of the binary splits).
    """
    _require_torch()
    right_mask = parent_mask - left_mask              # (n_nodes, K)
    log_sig     = F.logsigmoid(psi)                   # (B, n_nodes)
    log_sig_neg = F.logsigmoid(-psi)                  # (B, n_nodes)
    log_p = log_sig @ left_mask + log_sig_neg @ right_mask   # (B, K)
    p = torch.exp(log_p)
    return p / p.sum(dim=-1, keepdim=True)            # guard numerical drift


def sample_counts(
    proportions: torch.Tensor,  # (B, K)  rows on the simplex
    depth:       int = 100_000,
) -> torch.Tensor:              # (B, K)
    """
    Convert relative abundances to integer counts via Multinomial(depth, p),
    following the TaxaPLN convention (arXiv 2507.03588, total count 100,000).

    Drawn as a sequence of conditional Binomials down the K categories — O(K)
    batched ops, memory-safe for large B (avoids torch.distributions.Multinomial
    which materialises ``depth`` categorical samples per row).
    """
    _require_torch()
    p = proportions.clamp_min(0)
    p = p / p.sum(dim=-1, keepdim=True)
    B, K = p.shape
    counts    = torch.zeros(B, K, device=p.device)
    remaining = torch.full((B,), float(depth), device=p.device)
    tail      = p.flip(-1).cumsum(-1).flip(-1)          # tail[:,k] = sum_{j>=k} p_j
    for k in range(K - 1):
        cond = (p[:, k] / tail[:, k].clamp_min(1e-12)).clamp(0.0, 1.0)
        c = torch.distributions.Binomial(total_count=remaining, probs=cond).sample()
        counts[:, k] = c
        remaining = remaining - c
    counts[:, K - 1] = remaining
    return counts


# ── PLN-Tree rank-level structure & likelihood (TaxaPLN, arXiv 2507.03588) ─────
#
# Distinct from the LTN machinery above: instead of a single strictly-binary tree
# of interior nodes, TaxaPLN organises taxa into taxonomic RANK levels (kingdom..
# species), each parent's count split among a (possibly >2-way) group of children.
# Reuses the SAME assets/metaphlan3_tree.nwk asset and taxon set as the LTN path,
# but only needs each tip's pipe-delimited lineage string, not the pruned/binary
# ete3 topology.

_RANK_PREFIX = {
    "kingdom": "k__", "phylum": "p__", "class": "c__", "order": "o__",
    "family": "f__", "genus": "g__", "species": "s__",
}


def tip_lineage(tip_name: str) -> Optional[dict]:
    """Full 7-rank lineage {rank_name: value} for a MetaPhlAn3 pipe-delimited tip
    name, e.g. 'k__Bacteria|p__Firmicutes|...|s__Faecalibacterium_prausnitzii'.
    Generalises tree_tip_families (which extracts only the 'f__' rank) to all 7.
    Returns None if the tip isn't pipe-delimited or any rank is missing.
    """
    if "|" not in tip_name:
        return None
    parts = {p[:3]: p[3:].replace("_", " ") for p in tip_name.split("|") if len(p) > 3}
    lineage = {rank: parts.get(prefix) for rank, prefix in _RANK_PREFIX.items()}
    if any(v is None for v in lineage.values()):
        return None
    return lineage


def build_rank_levels(
    nwk_path: str,
    taxa_names: list,
    synonyms: Optional[dict] = None,
    min_level: str = "phylum",
) -> dict:
    """
    Build the taxonomic rank-level structure for TaxaPLN's hierarchical latent
    Markov chain: levels l=0..L-1 from ``min_level`` down to species, each level's
    nodes grouped under their level-(l-1) parent.

    Unlike load_and_prune_tree (which prunes/binarises the ete3 topology for the
    LTN binary tree-ratio transform), this only needs each tip's full
    pipe-delimited MetaPhlAn3 lineage string — no pruning, no resolve_polytomy
    (a bare ete3.Tree load is <1s vs. ~30s for the pruned/binarised tree).

    Parameters
    ----------
    nwk_path   : path to the .nwk Newick file (same asset as load_and_prune_tree)
    taxa_names : dataset column names, length K, SPECIES-level order — must match
                 the counts/b_n column order used elsewhere (i.e. already filtered
                 through load_and_prune_tree's matched-taxa list upstream)
    synonyms   : optional {old_tree_key: data_key}, as returned by build_synonym_map
    min_level  : coarsest rank kept as level 0 (drops ranks above it). Default
                 "phylum" drops "kingdom", which is ~degenerate for a stool cohort
                 (almost everything is Bacteria).

    Returns
    -------
    dict with:
      levels      : list[list] length L — level l's node identities (tuples of
                    lineage values from min_level..rank_l). Level L-1 (species) is
                    guaranteed to equal taxa_names order.
      membership  : list[FloatTensor] length L — membership[l] is (K_l, K); 1 if
                    leaf taxon j descends from level-l node i (generalises
                    parent_mask's semantics from per-tree-node to per-rank-level).
                    membership[L-1] is eye(K).
      parent_idx  : list length L — parent_idx[0] is None (root has no parent);
                    for l>=1, a LongTensor (K_l,) giving each level-l node's
                    parent's index within level l-1.
      K_per_level : list[int] length L
      rank_names  : list[str] length L — canonical rank name per level
    """
    _require_torch()
    ranks = list(_RANK_PREFIX.keys())
    if min_level not in ranks:
        raise ValueError(f"min_level must be one of {ranks}, got {min_level!r}")
    active_ranks = ranks[ranks.index(min_level):]
    L = len(active_ranks)

    tree = ete3.Tree(str(nwk_path), format=1)
    ds_key_to_tip = _build_ds_key_to_tip(tree, synonyms)

    K = len(taxa_names)
    paths = []  # length K; paths[j] = tuple of length L, taxon j's full path
    for t in taxa_names:
        tip = ds_key_to_tip.get(t)
        if tip is None:
            raise ValueError(
                f"Taxon {t!r} not found in tree tips — build_rank_levels expects "
                "taxa_names already filtered through load_and_prune_tree's "
                "matched-taxa list.")
        lineage = tip_lineage(tip)
        if lineage is None:
            raise ValueError(f"Tip {tip!r} (taxon {t!r}) has no parseable "
                              "pipe-delimited MetaPhlAn3 lineage.")
        paths.append(tuple(lineage[r] for r in active_ranks))

    levels: list = [None] * L
    membership: list = [None] * L
    parent_idx: list = [None] * L
    index_of_level: list = [None] * L

    for l in range(L):
        node_id_of_taxon = [paths[j][:l + 1] for j in range(K)]
        if l == L - 1:
            level_nodes = node_id_of_taxon           # species level: taxa_names order
        else:
            level_nodes = sorted(set(node_id_of_taxon))
        levels[l] = level_nodes
        index_of = {nid: i for i, nid in enumerate(level_nodes)}
        index_of_level[l] = index_of
        K_l = len(level_nodes)

        mem = torch.zeros(K_l, K, dtype=torch.float32)
        for j in range(K):
            mem[index_of[node_id_of_taxon[j]], j] = 1.0
        membership[l] = mem

        if l == 0:
            parent_idx[l] = None
        else:
            prev_index_of = index_of_level[l - 1]
            pidx = torch.zeros(K_l, dtype=torch.long)
            for nid, i in index_of.items():
                pidx[i] = prev_index_of[nid[:-1]]
            parent_idx[l] = pidx

    if len(set(levels[-1])) != K:
        raise RuntimeError(
            f"{K - len(set(levels[-1]))} duplicate species-level lineage paths — "
            "two different taxa resolved to the same tree lineage.")

    log.info(f"Built rank levels ({min_level}→species): L={L} levels, "
             f"sizes={[len(lv) for lv in levels]}.")
    return dict(
        levels=levels,
        membership=membership,
        parent_idx=parent_idx,
        K_per_level=[len(lv) for lv in levels],
        rank_names=list(active_ranks),
    )


def segment_log_softmax(
    z:         torch.Tensor,  # (B, K_l)
    group_idx: torch.Tensor,  # (K_l,) long, values in [0, n_groups)
    n_groups:  int,
) -> torch.Tensor:            # (B, K_l) — log-softmax computed WITHIN each group
    """
    Log-softmax of ``z`` computed separately within each sibling group defined by
    ``group_idx`` (e.g. all level-(l+1) nodes sharing the same level-l parent).
    Numerically stable via scatter-reduce max-subtraction + scatter-add logsumexp
    — the grouped analogue of F.log_softmax's stability trick.
    """
    _require_torch()
    B = z.shape[0]
    idx = group_idx.unsqueeze(0).expand(B, -1)
    group_max = z.new_full((B, n_groups), float("-inf"))
    group_max.scatter_reduce_(1, idx, z, reduce="amax", include_self=True)
    z_shift = z - group_max.gather(1, idx)
    group_sumexp = z.new_zeros(B, n_groups)
    group_sumexp.scatter_add_(1, idx, z_shift.exp())
    log_denom = group_sumexp.clamp_min(1e-30).log().gather(1, idx)
    return z_shift - log_denom


def poisson_root_loglik(
    x0: torch.Tensor,  # (B, K_0) observed counts at the root rank level
    z0: torch.Tensor,  # (B, K_0) latent log-rate at the root rank level
) -> torch.Tensor:     # (B,)
    """
    Poisson log-likelihood at the root rank level (TaxaPLN, arXiv 2507.03588):
    X_k^0 | Z_k^0 ~ Poisson(exp(Z_k^0)). Drops the log(X!) normalising constant
    (constant w.r.t. the parameters), matching ltn_log_likelihood's convention.
    Averaged (not summed) over the K_0 root nodes, for scale-comparability across
    different min_level/L choices.

    z0 is clamped before exp() -- realistic root-level log-rates are at most
    ~log(count_depth) (<=~12 for depth=100,000), so a generous clamp at 20 only
    guards against training-instability blowup (an unconstrained NN output down
    an exponential link is a standard overflow risk for Poisson-family models),
    never affects normal training.
    """
    _require_torch()
    return (x0 * z0 - z0.clamp(max=20.0).exp()).mean(dim=-1)


def multinomial_level_loglik(
    x_l:        torch.Tensor,  # (B, K_l) observed counts at level l
    z_l:        torch.Tensor,  # (B, K_l) latent logits at level l
    parent_idx: torch.Tensor,  # (K_l,) long — level-l node's parent index in level l-1
    x_parent:   torch.Tensor,  # (B, K_{l-1}) observed counts at level l-1
) -> torch.Tensor:             # (B,)
    """
    Multinomial log-likelihood for one PLN-Tree level transition (TaxaPLN, arXiv
    2507.03588): each parent's count is split among its children via
    Multinomial(X_parent, softmax(Z_children)), softmax computed WITHIN each
    sibling group (segment_log_softmax). Drops the multinomial normalising
    constant and averages over active (nonzero-parent) nodes, mirroring
    ltn_log_likelihood's active-node-averaging convention.
    """
    _require_torch()
    n_groups = x_parent.shape[-1]
    log_p  = segment_log_softmax(z_l, parent_idx, n_groups)   # (B, K_l)
    term   = x_l * log_p                                      # (B, K_l)
    parent_total = x_parent.gather(
        1, parent_idx.unsqueeze(0).expand(x_l.shape[0], -1))  # (B, K_l)
    active = (parent_total > 0).float()
    denom  = active.sum(dim=-1).clamp_min(1.0)
    return (term * active).sum(dim=-1) / denom
