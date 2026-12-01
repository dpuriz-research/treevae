#!/usr/bin/env python
"""
build_gtdb_tree.py — one-time preprocessing: build assets/gtdb_tree.nwk from GTDB's
bac120 + ar53 reference trees, relabeled into MetaPhlAn3's pipe-delimited tip format
so the existing tree.py pipeline (get_tree_taxa/build_synonym_map/tree_tip_families/
load_and_prune_tree) works completely unmodified on it. See the "GTDB tree swap"
plan for the design rationale.

Usage:
    python experiments/build_gtdb_tree.py [--cache-dir DIR] [--out assets/gtdb_tree.nwk]

Downloads (if not already cached) from https://data.gtdb.ecogenomic.org/releases/latest/:
    bac120.tree.gz, bac120_taxonomy.tsv.gz, ar53.tree.gz, ar53_taxonomy.tsv.gz
"""
import argparse
import gzip
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import types as _types
if sys.version_info >= (3, 13):
    _cgi = _types.ModuleType("cgi")
    _cgi.FieldStorage = object
    sys.modules.setdefault("cgi", _cgi)
import ete3

GTDB_BASE = "https://data.gtdb.ecogenomic.org/releases/latest/"
_SUFFIX_RE = re.compile(r"_[A-Z]+$")


def _download(cache_dir: Path, fname: str) -> Path:
    dest = cache_dir / fname
    if dest.exists():
        print(f"[gtdb] using cached {dest}")
        return dest
    cache_dir.mkdir(parents=True, exist_ok=True)
    url = GTDB_BASE + fname
    print(f"[gtdb] downloading {url} -> {dest}")
    urllib.request.urlretrieve(url, dest)
    return dest


def _load_taxonomy(tsv_gz: Path) -> dict:
    """{accession: {rank_letter: name}} from a GTDB *_taxonomy.tsv(.gz) file."""
    lineage: dict = {}
    with gzip.open(tsv_gz, "rt") as f:
        for line in f:
            acc, lin = line.rstrip("\n").split("\t", 1)
            fields = {}
            for tok in lin.split(";"):
                fields[tok[0]] = tok[3:]  # 'p__Foo' -> {'p': 'Foo'}
            lineage[acc] = fields
    return lineage


def _clean(token: str) -> str:
    """Strip GTDB's polyphyletic-split suffix (_A/_B/_C/...) and normalise spacing."""
    token = token.strip().replace(" ", "_")
    return _SUFFIX_RE.sub("", token)


def _pipe_label(fields: dict, kingdom: str) -> str:
    """Build a MetaPhlAn3-style 'k__..|p__..|c__..|o__..|f__..|g__..|s__..' tip
    label from a GTDB lineage dict, so tree._tip_to_dataset_key/tree_tip_families
    parse it identically to the real MetaPhlAn3 tree."""
    p, c, o, fam, g = (_clean(fields.get(r, "")) for r in "pcofg")
    s_full = fields.get("s", "")
    genus, _, epithet = s_full.partition(" ")
    species = f"{_clean(genus)}_{_clean(epithet)}" if epithet else _clean(genus)
    return f"k__{kingdom}|p__{p}|c__{c}|o__{o}|f__{fam}|g__{g}|s__{species}"


def _relabel(tree_path: Path, lineage: dict, kingdom: str) -> "ete3.Tree":
    print(f"[gtdb] parsing {tree_path} …")
    tree = ete3.Tree(str(tree_path), format=1, quoted_node_names=True)
    n_matched, n_missing = 0, 0
    seen: set = set()
    dupes: list = []
    for leaf in tree.get_leaves():
        fields = lineage.get(leaf.name)
        if fields is None:
            n_missing += 1
            continue
        label = _pipe_label(fields, kingdom)
        if label in seen:
            # GTDB's reference tree carries more than one representative genome
            # for some species clusters -- relabeling collapses those to the same
            # pipe-delimited name, which ete3.prune() then rejects as ambiguous.
            # Keep the first tip encountered per species, drop the rest.
            dupes.append(leaf)
            continue
        seen.add(label)
        leaf.name = label
        n_matched += 1
    if dupes:
        print(f"[gtdb] {kingdom}: dropping {len(dupes)} duplicate-species tips "
              f"(same GTDB species, extra representative genome)")
        for leaf in dupes:
            leaf.delete(preserve_branch_length=True)
    print(f"[gtdb] {kingdom}: relabeled {n_matched} tips ({n_missing} tips had no "
          f"taxonomy row and were left as raw accessions -- unreachable downstream)")
    return tree


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=str(ROOT / "data" / "large_files" / "gtdb_raw"))
    ap.add_argument("--out", default=str(ROOT / "assets" / "gtdb_tree.nwk"))
    args = ap.parse_args()
    cache_dir = Path(args.cache_dir)

    bac_tree_f = _download(cache_dir, "bac120.tree.gz")
    bac_tax_f  = _download(cache_dir, "bac120_taxonomy.tsv.gz")
    ar_tree_f  = _download(cache_dir, "ar53.tree.gz")
    ar_tax_f   = _download(cache_dir, "ar53_taxonomy.tsv.gz")

    import shutil
    for gz in (bac_tree_f, ar_tree_f):
        plain = gz.with_suffix("")
        if not plain.exists():
            with gzip.open(gz, "rt") as fin, open(plain, "w") as fout:
                shutil.copyfileobj(fin, fout)

    bac_lineage = _load_taxonomy(bac_tax_f)
    ar_lineage  = _load_taxonomy(ar_tax_f)
    print(f"[gtdb] taxonomy rows: bacteria={len(bac_lineage)} archaea={len(ar_lineage)}")

    bac_tree = _relabel(bac_tree_f.with_suffix(""), bac_lineage, "Bacteria")
    ar_tree  = _relabel(ar_tree_f.with_suffix(""), ar_lineage, "Archaea")

    root = ete3.Tree()
    root.add_child(bac_tree, dist=1.0)
    root.add_child(ar_tree, dist=1.0)

    out_path = Path(args.out)
    root.write(outfile=str(out_path), format=1)
    n_leaves = len(root.get_leaves())
    print(f"[gtdb] wrote {out_path} ({n_leaves} total tips)")


if __name__ == "__main__":
    main()
