#!/usr/bin/env python
"""
build_hmc_denovo_tree.py — one-time preprocessing: build a *phylogenetically
grounded* genus-level tree for the Human Microbiome Compendium (HMC) DE NOVO
from the Greengenes2 reference 16S sequences that ship inside ``hmc_data/``.

Why this exists
---------------
HMC is 16S data classified against **Greengenes2** (``gg2-2022.10-cref99``).
The previous HMC tree (``tree_mode='metaphlan'``) pruned MetaPhlAn3's *shotgun
species* tree to genus by name-matching — the wrong phylogeny for 16S data.
Here we instead pick one representative gg2 16S sequence per HMC taxon, align
them (MAFFT) and infer a tree (FastTree), giving a real sequence-derived
phylogeny over exactly the HMC genus-level taxa. The output tip labels are the
HMC dot-lineage column names, so ``tree.load_denovo_tree`` +
``build_transform_matrices`` consume it unchanged (same contract as
``prune_tree_to_genera`` / ``build_gtdb_tree.py``).

Careful NA handling
-------------------
HMC taxa columns are 6-rank dot lineages ``Domain.Phylum.Class.Order.Family.Genus``
with unclassified ranks written ``NA`` (e.g. ``…Erysipelotrichaceae.NA`` — a real,
distinct, unclassified-genus taxon; and deeper cases like
``Bacillota.Clostridia.NA.NA.NA``). Each such taxon is kept as its **own tip**,
keyed by its full lineage, and matched to a representative sequence at the
**deepest rank it actually has that also exists in gg2** (genus → family → order
→ … ). Two different ``Family.NA`` taxa are therefore never merged. A taxon with
no gg2 match at any rank is dropped and reported (excluded from tree-based
models, exactly as metaphlan-pruning already drops unmatched genera).

Determinism
-----------
Representative = the **longest** gg2 sequence at the matched rank (ties broken by
lexicographically smallest feature ID). No random draws.

Prevalence scope
----------------
The tree is built over stool taxa passing ``--min-prevalence`` (default 0.05, a
comfortable superset of the model's own 0.15 cut) so the asset covers whatever a
``min_prevalence>=0.15`` config selects, while keeping the alignment small
(~hundreds of tips) and high quality. ``load_denovo_tree`` later prunes it to the
exact taxa a given run selects.

Usage
-----
    conda install -n genai -c bioconda mafft fasttree      # one-time (tools)
    pip install biopython                                  # one-time (parsing)
    python experiments/build_hmc_denovo_tree.py            # ~1-2 min

Outputs
-------
    assets/hmc_denovo_tree.nwk                 — the tree (tips = HMC dot lineages)
    assets/hmc_eda/hmc_denovo_tree_map.csv     — audit: taxon, match_rank, feature_id
"""
import argparse
import csv
import gzip
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import types as _types
if sys.version_info >= (3, 13):
    _cgi = _types.ModuleType("cgi")
    _cgi.FieldStorage = object
    sys.modules.setdefault("cgi", _cgi)
import ete3  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from treevae.hmc import _stool_projects  # reuse the exact stool project filter  # noqa: E402

# HMC lineage token position -> gg2 rank letter (Domain.Phylum.Class.Order.Family.Genus)
RANK_LETTERS = ["d", "p", "c", "o", "f", "g"]
# strip GTDB polyphyletic-split suffixes: _A / _258483 / _A_73129 (letters and/or digits)
_SUF = re.compile(r"(_[A-Z]+)?(_\d+)?$")


def _find_tool(*names: str) -> str:
    """Locate an external tool on PATH or in the running interpreter's bin dir
    (bioconda installs land next to sys.executable, which may not be on PATH)."""
    bindir = Path(sys.executable).parent
    for nm in names:
        hit = shutil.which(nm) or (str(bindir / nm) if (bindir / nm).exists() else None)
        if hit:
            return hit
    return names[0]


def _strip(tok: str) -> str:
    """Suffix-stripped, lower-cased rank name for cross-nomenclature matching."""
    prev = None
    t = tok.strip()
    while t != prev:                      # peel repeated suffixes (Gemmiger_A_73129 → Gemmiger)
        prev, t = t, _SUF.sub("", t)
    return t.lower()


# ── 1. select stool taxa by prevalence (compact fork of hmc.build_hmc_dataset pass-1) ──
def select_taxa(data_dir: Path, min_prevalence: float, sample_type: str,
                chunksize: int) -> list:
    md = pd.read_csv(data_dir / "sample_metadata.tsv", sep="\t")
    proj = pd.read_csv(data_dir / "projects.csv")
    md["sample"] = md["project"].astype(str) + "_" + md["srr"].astype(str)
    if sample_type:
        keep_proj = _stool_projects(proj, sample_type)
        md = md[md["project"].isin(keep_proj)]
    keep_samples = set(md["sample"])
    print(f"[denovo] {sample_type!r} samples: {len(keep_samples)}")

    table_path = data_dir / "taxonomic_table.csv.gz"
    taxa_cols = [c for c in pd.read_csv(table_path, index_col=0, nrows=0).columns
                 if c != "sample"]
    nnz = np.zeros(len(taxa_cols), dtype=np.int64)
    n_kept = 0
    for chunk in pd.read_csv(table_path, index_col=0, chunksize=chunksize):
        chunk = chunk[chunk["sample"].isin(keep_samples)]
        if chunk.empty:
            continue
        nnz += (chunk[taxa_cols].to_numpy() > 0).sum(axis=0)
        n_kept += len(chunk)
    prev = nnz / max(n_kept, 1)
    taxa = [t for t, keep in zip(taxa_cols, prev >= min_prevalence) if keep]
    print(f"[denovo] prevalence≥{min_prevalence}: {len(taxa)} taxa (of {len(taxa_cols)}), "
          f"N={n_kept}")
    return taxa


# ── 2. gg2 reference: feature-id → stripped lineage, and rank→name→[feature_ids] ──
def load_gg2(data_dir: Path):
    tax_qza = data_dir / "gg2-2022.10-cref99.tax.tsv.qza"
    fna_qza = data_dir / "gg2-2022.10-cref99.reps.fna.qza"

    # rank letter -> {stripped_name -> [feature_id, ...]}
    rank_index: dict = {r: {} for r in RANK_LETTERS}
    with zipfile.ZipFile(tax_qza) as z:
        name = next(n for n in z.namelist() if n.endswith("data/taxonomy.tsv"))
        with z.open(name) as fh:
            next(fh)  # header
            for line in fh:
                parts = line.decode().rstrip("\n").split("\t")
                if len(parts) < 2:
                    continue
                fid = parts[0]
                for tok in parts[1].split(";"):
                    tok = tok.strip()
                    if len(tok) > 3 and tok[0] in rank_index and tok[1:3] == "__":
                        nm = _strip(tok[3:])
                        if nm:
                            rank_index[tok[0]].setdefault(nm, []).append(fid)

    # feature-id -> sequence (only what we might use; file is small ~17 MB)
    seqs: dict = {}
    with zipfile.ZipFile(fna_qza) as z:
        name = next(n for n in z.namelist() if n.endswith("data/dna-sequences.fasta"))
        with z.open(name) as fh:
            fid, buf = None, []
            for raw in fh:
                ln = raw.decode().rstrip("\n")
                if ln.startswith(">"):
                    if fid is not None:
                        seqs[fid] = "".join(buf)
                    fid, buf = ln[1:].split()[0], []
                else:
                    buf.append(ln)
            if fid is not None:
                seqs[fid] = "".join(buf)
    print(f"[denovo] gg2: {len(seqs)} reference sequences; "
          f"{len(rank_index['g'])} genera / {len(rank_index['f'])} families indexed")
    return rank_index, seqs


def _pick_representative(feature_ids: list, seqs: dict):
    """Longest sequence (tie → smallest feature id); None if none have a sequence."""
    cand = [(len(seqs[f]), f) for f in feature_ids if f in seqs and seqs[f]]
    if not cand:
        return None
    # max length, then min id: sort by (-len, id) and take first
    cand.sort(key=lambda t: (-t[0], t[1]))
    return cand[0][1]


# ── 3. match each HMC taxon to a representative via the deepest available rank ──
def match_taxa(taxa: list, rank_index: dict, seqs: dict):
    """Return (records, reps) where records=[(taxon, match_rank, feature_id_or_'')],
    reps=[(safe_id, taxon, sequence)] for the matched taxa (in taxa order)."""
    records, reps = [], []
    counts = {"g": 0, "f": 0, "o": 0, "c": 0, "p": 0, "d": 0, "dropped": 0}
    for taxon in taxa:
        toks = taxon.split(".")
        fid = None
        matched_rank = None
        # walk genus → domain, take the deepest non-NA rank present in gg2
        for i in range(len(RANK_LETTERS) - 1, -1, -1):
            if i >= len(toks):
                continue
            tok = toks[i]
            if not tok or tok == "NA":
                continue
            rl = RANK_LETTERS[i]
            key = _strip(tok)
            if key in rank_index[rl]:
                fid = _pick_representative(rank_index[rl][key], seqs)
                if fid is not None:
                    matched_rank = rl
                    break
        if fid is None:
            counts["dropped"] += 1
            records.append((taxon, "dropped", ""))
            continue
        counts[matched_rank] += 1
        safe_id = f"t{len(reps):05d}"
        reps.append((safe_id, taxon, seqs[fid]))
        records.append((taxon, matched_rank, fid))
    print(f"[denovo] matched: genus={counts['g']} family={counts['f']} order={counts['o']} "
          f"class={counts['c']} phylum={counts['p']} domain={counts['d']} | "
          f"dropped={counts['dropped']}  → {len(reps)} tips")
    return records, reps


# ── 4. MAFFT + FastTree, then relabel tips to HMC lineage keys ──
def build_tree(reps: list, mafft: str, fasttree: str, threads: int, workdir: Path):
    fasta = workdir / "reps.fna"
    aln = workdir / "reps.aln"
    raw_nwk = workdir / "reps.nwk"
    with open(fasta, "w") as fh:
        for safe_id, _taxon, seq in reps:
            fh.write(f">{safe_id}\n{seq}\n")

    print(f"[denovo] MAFFT aligning {len(reps)} sequences …")
    with open(aln, "w") as out:
        subprocess.run([mafft, "--auto", "--thread", str(threads), str(fasta)],
                       check=True, stdout=out)
    print("[denovo] FastTree inferring topology …")
    with open(raw_nwk, "w") as out:
        subprocess.run([fasttree, "-nt", "-gtr", str(aln)], check=True, stdout=out)

    tree = ete3.Tree(str(raw_nwk), format=1)
    id_to_taxon = {safe_id: taxon for safe_id, taxon, _ in reps}
    for leaf in tree.get_leaves():
        leaf.name = id_to_taxon[leaf.name]        # KeyError here = a tip vanished = bug
    tree.resolve_polytomy(recursive=True)         # strictly binary (repo idiom)
    K = len(tree.get_leaves())
    n_interior = sum(1 for n in tree.traverse() if not n.is_leaf())
    if n_interior != K - 1:
        raise RuntimeError(f"tree not strictly binary: {n_interior} interior for {K} leaves")
    print(f"[denovo] tree verified strictly binary: {K} leaves, {n_interior} interior nodes")
    return tree


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "hmc_data"))
    ap.add_argument("--out", default=str(ROOT / "assets" / "hmc_denovo_tree.nwk"))
    ap.add_argument("--map-out",
                    default=str(ROOT / "assets" / "hmc_eda" / "hmc_denovo_tree_map.csv"))
    ap.add_argument("--min-prevalence", type=float, default=0.05,
                    help="stool prevalence cut for tree coverage (superset of the model's cut)")
    ap.add_argument("--sample-type", default="stool")
    ap.add_argument("--chunksize", type=int, default=20_000)
    ap.add_argument("--mafft", default=_find_tool("mafft"))
    ap.add_argument("--fasttree", default=_find_tool("FastTree", "fasttree"))
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    data_dir = Path(args.data_dir)

    taxa = select_taxa(data_dir, args.min_prevalence, args.sample_type, args.chunksize)
    rank_index, seqs = load_gg2(data_dir)
    records, reps = match_taxa(taxa, rank_index, seqs)
    if len(reps) < 4:
        raise SystemExit(f"only {len(reps)} taxa matched gg2 — cannot build a tree")

    with tempfile.TemporaryDirectory() as td:
        tree = build_tree(reps, args.mafft, args.fasttree, args.threads, Path(td))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(outfile=str(out_path), format=1, quoted_node_names=True)
    print(f"[denovo] wrote {out_path}")

    map_path = Path(args.map_out)
    map_path.parent.mkdir(parents=True, exist_ok=True)
    with open(map_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["taxon", "match_rank", "feature_id"])
        w.writerows(records)
    print(f"[denovo] wrote audit map {map_path} ({len(records)} taxa)")


if __name__ == "__main__":
    main()
