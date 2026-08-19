"""Phylogenetic / taxonomic tree loading + interactive Plotly rendering.

Imports load only ``src/treevae/tree.py`` because importing the ``treevae`` package
initializes model modules that require torch. The tree utility module injects a
``cgi`` stub so ete3 loads on Python 3.13 (cgi was removed). Trees are cached as
resources; the Plotly figure is built on demand from a cheap layout.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from . import io
from .paths import METAPHLAN_TREE, SRC


@st.cache_resource(show_spinner=False)
def _tree_utils():
    path = SRC / "treevae" / "tree.py"
    spec = importlib.util.spec_from_file_location("_cmd_eda_tree_utils", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load tree utilities from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _clean_label(name: str) -> str:
    """Human-readable leaf label from a dataset key or lineage string."""
    if name.startswith("species:"):
        return name.split(":", 1)[1]
    if "." in name:
        return name.split(".")[-1]
    if "|" in name:
        return name.split("|")[-1]
    return name


@st.cache_resource(show_spinner="Pruning MetaPhlAn3 tree to cMD taxa…")
def cmd_tree(min_prevalence: float = 0.15):
    """MetaPhlAn3 species tree pruned to the prevalent stool taxa."""
    tree_utils = _tree_utils()
    ds = io.get_cmd_dataset(body_site="stool", min_prevalence=min_prevalence)
    data_taxa = ds["taxa"]
    tree_taxa = tree_utils.get_tree_taxa(str(METAPHLAN_TREE))
    syn = tree_utils.build_synonym_map(
        tree_taxa, data_taxa,
        tree_family=tree_utils.tree_tip_families(str(METAPHLAN_TREE)),
        data_family=io.cmd_data_families())
    tree, matched = tree_utils.load_and_prune_tree(
        str(METAPHLAN_TREE), data_taxa, synonyms=syn)
    return tree, matched


@st.cache_resource(show_spinner="Rebuilding this run's exact tree…")
def run_tree(ref_run: str):
    """Rebuild the exact tree a trained run's own build_dataset()/
    build_hmc_dataset() call pruned to (same tree_path, same taxa post
    synonym-matching), instead of the generic prevalence-slider tree above —
    for a cohort with e.g. exclude_studies/row_filter/batch_presence_filters
    set, the generic tree's taxa set can differ from what the run actually
    trained on. Needs torch (to read the checkpoint), unlike the rest of this
    module — imported lazily here only."""
    from . import models
    ck, bundle = models._bundle(ref_run)
    cfg = ck["config"]
    taxa = list(bundle["taxa"])
    tree_utils = _tree_utils()
    if cfg.get("loader", "cmd") == "hmc":
        if cfg.get("tree_mode", "metaphlan") == "taxonomy":
            return tree_utils.build_taxonomy_tree(taxa), taxa
        tree_path = str(models.ROOT / cfg["tree_path"])
        return tree_utils.prune_tree_to_genera(tree_path, taxa)
    tree_path = str(models.ROOT / cfg["tree_path"])
    tree_taxa = tree_utils.get_tree_taxa(tree_path)
    syn = tree_utils.build_synonym_map(
        tree_taxa, taxa,
        tree_family=tree_utils.tree_tip_families(tree_path),
        data_family=io.cmd_data_families())
    return tree_utils.load_and_prune_tree(tree_path, taxa, synonyms=syn)


@st.cache_resource(show_spinner="Building HMC taxonomy tree…")
def hmc_tree(min_prevalence: float = 0.15, max_samples: int = 5000):
    """Genus-level binary taxonomy tree over prevalent HMC genera."""
    tree_utils = _tree_utils()
    ds = io.get_hmc_dataset(max_samples=max_samples, min_prevalence=min_prevalence)
    taxa = ds["taxa"]
    tree = tree_utils.build_taxonomy_tree(taxa)
    return tree, taxa


def _layout(tree):
    """Rectangular cladogram coordinates for an ete3 tree."""
    leaves = tree.get_leaves()
    y = {lf: i for i, lf in enumerate(leaves)}
    x = {}
    for node in tree.traverse("preorder"):
        x[node] = 0 if node.up is None else x[node.up] + 1
    for node in tree.traverse("postorder"):
        if not node.is_leaf():
            y[node] = float(np.mean([y[c] for c in node.children]))
    return x, y, leaves


def tree_figure(tree, title: str = "", max_labels: int = 160) -> go.Figure:
    x, y, leaves = _layout(tree)

    edge_x, edge_y = [], []
    for node in tree.traverse():
        if node.up is not None:
            x0, y0 = x[node.up], y[node.up]
            x1, y1 = x[node], y[node]
            edge_x += [x0, x0, x1, None]   # elbow: vertical then horizontal
            edge_y += [y0, y1, y1, None]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=edge_x, y=edge_y, mode="lines",
        line=dict(color="#888", width=1), hoverinfo="skip", showlegend=False))

    lx = [x[lf] for lf in leaves]
    ly = [y[lf] for lf in leaves]
    labels = [_clean_label(lf.name) for lf in leaves]
    show_text = len(leaves) <= max_labels
    fig.add_trace(go.Scatter(
        x=lx, y=ly, mode="markers+text" if show_text else "markers",
        marker=dict(size=6, color="#3b75af"),
        text=labels if show_text else None,
        textposition="middle right", textfont=dict(size=9),
        hovertext=labels, hoverinfo="text", showlegend=False))

    fig.update_layout(
        title=title, height=max(420, 16 * len(leaves)),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False, autorange="reversed"),
        margin=dict(l=10, r=220, t=40, b=10), plot_bgcolor="white")
    return fig
