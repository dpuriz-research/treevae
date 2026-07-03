"""On-the-fly generation from trained checkpoints, for the Alpha/Beta tabs.

This is the dashboard-side counterpart of ``experiments/evaluate_suite.py``: it
discovers training runs that have a ``best_model.pt``, lazily builds the data+tree
bundle from a *reference* run's config (``treevae.load_bundle``), rebuilds each model
(``treevae.build_model``) and draws batch-conditional samples
(``model.generate(..., return_counts=True)``).

Everything torch-related is **lazily imported and cached**, so a dashboard install
without torch (or without the ``outputs/`` checkpoints) still runs — the model
overlays just stay hidden (see :func:`torch_available`).
"""

from __future__ import annotations

import numpy as np
import streamlit as st

from .paths import OUTPUTS_DIR, ROOT

# nice labels + stable colours per model family (mirrors evaluate_suite.py)
NICE = {"tree": "Tree VAE", "flat": "Tree-free", "mbgan": "MB-GAN",
        "dm_tree": "DirTree-MN", "dm_flat": "Dir-MN", "re": "Tree VAE (RE)",
        "taxapln": "TaxaPLN", "taxapln_zi": "TaxaPLN (ZI)"}
COLOR = {"tree": "#2ca02c", "flat": "#d62728", "mbgan": "#9467bd",
         "dm_tree": "#1f77b4", "dm_flat": "#ff7f0e", "re": "#17becf",
         "taxapln": "#8c564b", "taxapln_zi": "#e377c2"}
REAL_COLOR = "#3b75af"


def torch_available() -> bool:
    """True if torch + the treevae package import (needed for model overlays)."""
    try:
        import torch  # noqa: F401
        import treevae  # noqa: F401  (paths.py already put src/ on sys.path)
        return True
    except Exception:
        return False


def nice_name(model_type: str) -> str:
    return NICE.get(model_type, model_type)


# ── discovery ──────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def find_model_runs(_outputs: str = str(OUTPUTS_DIR)) -> list[dict]:
    """Every run dir under outputs/ with a best_model.pt, with a cheap header read.

    Returns dicts: name (rel path), path, model_type, K, n_batches, source (loader),
    label_col / batch_col, trained_at (formatted mtime of best_model.pt — the
    checkpoint is written when training finishes, so this is "when trained")
    — enough to group comparable cohorts in the UI.
    """
    from datetime import datetime
    from pathlib import Path
    import torch

    root = Path(_outputs)
    out: list[dict] = []
    if not root.exists():
        return out
    for ckpt in sorted(root.rglob("best_model.pt")):
        try:
            ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        except Exception:
            continue
        cfg = ck.get("config", {})
        mtime = ckpt.stat().st_mtime
        out.append(dict(
            name=str(ckpt.parent.relative_to(root)),
            path=str(ckpt.parent),
            model_type=ck.get("model_type", "tree"),
            K=int(ck.get("K", -1)),
            n_batches=int(ck.get("n_batches", -1)),
            source=cfg.get("loader", "cmd"),
            label_col=cfg.get("label_col", "disease"),
            batch_col=cfg.get("batch_col", "study_name"),
            mtime=mtime,
            trained_at=datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M"),
        ))
    out.sort(key=lambda r: r["mtime"], reverse=True)
    return out


@st.cache_data(show_spinner=False)
def find_run_dirs(_outputs: str = str(OUTPUTS_DIR)) -> list[dict]:
    """Every run dir under outputs/ with a best_model.pt — torch-FREE (no checkpoint
    load), for the management/delete tab. dicts: name, path, trained_at, size_mb."""
    from datetime import datetime
    from pathlib import Path
    root = Path(_outputs)
    out: list[dict] = []
    if not root.exists():
        return out
    for ckpt in sorted(root.rglob("best_model.pt")):
        d = ckpt.parent
        size = sum(f.stat().st_size for f in d.rglob("*")
                   if f.is_file() and not f.is_symlink())
        out.append(dict(name=str(d.relative_to(root)), path=str(d),
                        trained_at=datetime.fromtimestamp(ckpt.stat().st_mtime)
                                           .strftime("%Y-%m-%d %H:%M"),
                        size_mb=round(size / 1e6, 1)))
    out.sort(key=lambda r: r["trained_at"], reverse=True)
    return out


def delete_run(path: str) -> None:
    """Permanently delete a run directory. Guarded: must be a real directory
    strictly inside outputs/ (never outputs/ itself, never a symlink — the raw
    data dir is a symlink under outputs/) that actually looks like a run."""
    import shutil
    from pathlib import Path
    p, out = Path(path).resolve(), OUTPUTS_DIR.resolve()
    if not p.is_dir() or p.is_symlink():
        raise ValueError(f"not a deletable directory: {p}")
    if p == out or not p.is_relative_to(out):
        raise ValueError(f"refusing to delete outside outputs/: {p}")
    if not ((p / "best_model.pt").exists() or (p / "training_history.csv").exists()):
        raise ValueError(f"{p} is not a run dir (no checkpoint / history)")
    shutil.rmtree(p)


def clear_run_caches() -> None:
    """Drop cached run discovery + per-run bundle/model so freshly trained or
    deleted runs are picked up on the next render."""
    for fn in (find_model_runs, find_run_dirs, _bundle, _model,
               batch_sort_options, top_batches):
        try:
            fn.clear()
        except Exception:
            pass


def run_source(ref_run: str) -> str:
    """The 'source' (cfg['loader'], e.g. 'cmd'/'hmc') of a run path, for scoping
    filter presets per data source. Falls back to 'cmd' if not found."""
    for r in find_model_runs():
        if r["path"] == ref_run:
            return r["source"]
    return "cmd"


# ── bundle / model construction (heavy, cached as resources) ───────────────────
@st.cache_resource(show_spinner="Building data + tree bundle from checkpoint…")
def _bundle(ref_run: str):
    import torch
    from treevae import load_bundle
    ck = torch.load(f"{ref_run}/best_model.pt", map_location="cpu", weights_only=False)
    bundle = load_bundle(ck["config"], ROOT)
    return ck, bundle


@st.cache_resource(show_spinner="Loading model checkpoint…")
def _model(run: str, ref_run: str):
    import torch
    from treevae import build_model
    ck = torch.load(f"{run}/best_model.pt", map_location="cpu", weights_only=False)
    _, bundle = _bundle(ref_run)
    if int(ck["K"]) != int(bundle["K"]):
        raise ValueError(
            f"{run} has K={ck['K']} but the reference cohort has K={bundle['K']} — "
            "pick models trained on the same source/cohort to compare them.")
    model = build_model(ck, bundle, torch.device("cpu"))
    return model, ck.get("model_type", "tree")


# ── batches ────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def batch_sort_options(ref_run: str) -> list[str]:
    """BATCH_SORTS labels available for this cohort.

    'Non-healthy *' needs a per-sample 'disease' column, absent for some
    sources (e.g. HMC, where disease/condition is only known per-project).
    """
    from . import io
    _, bundle = _bundle(ref_run)
    md = bundle["metadata"]
    return list(io.BATCH_SORTS) if "disease" in md.columns else ["Batch size"]


@st.cache_data(show_spinner=False)
def top_batches(ref_run: str, n: int, sort_by: str = "size", min_n: int = 0
                ) -> list[tuple[int, str, int]]:
    """(batch_idx, batch_label, count) for the n batches ranked by ``sort_by``.

    sort_by: 'size' (most samples, default) | 'non_healthy' (most non-healthy
    samples) | 'non_healthy_frac' (highest non-healthy fraction) — the latter
    two need a 'disease' column and silently fall back to 'size' without one.
    """
    from . import io
    _, bundle = _bundle(ref_run)
    md = bundle["metadata"]
    idx2lab = (md.groupby("batch_idx")["batch_label"].first().to_dict()
               if "batch_label" in md.columns else {})
    cnt = md.groupby("batch_idx").size()
    eligible = cnt.index
    if min_n and min_n > 0:
        eligible = cnt[cnt >= int(min_n)].index
        md = md[md["batch_idx"].isin(eligible)]
        cnt = cnt.reindex(eligible)

    if sort_by in ("non_healthy", "non_healthy_frac") and "disease" in md.columns:
        nh = io.is_non_healthy(md["disease"]).groupby(md["batch_idx"]).sum()
        score = (nh / cnt) if sort_by == "non_healthy_frac" else nh
    else:
        score = cnt

    order = score.dropna().sort_values(ascending=False).index[:n]
    return [(int(bi), str(idx2lab.get(int(bi), bi)), int(cnt[bi])) for bi in order]


# ── cohort metadata + filtering (for the Real-vs-models filter UIs) ────────────
def cohort_metadata(ref_run: str):
    """The cohort's sample metadata (positionally aligned with counts / b_n)."""
    _, bundle = _bundle(ref_run)
    return bundle["metadata"]


@st.cache_data(show_spinner=False)
def cohort_richness(ref_run: str) -> np.ndarray:
    """Per-sample richness (# non-zero taxa) of the cohort's real counts,
    positionally aligned with :func:`cohort_metadata` / ``b_n`` — backs the
    richness range filter in the Real-vs-models tabs' filter expander."""
    _, bundle = _bundle(ref_run)
    counts = bundle["dataset"].counts.numpy()
    return (counts > 0).sum(1)


def _cohort_mask(bundle, filter_col: str = "(none)",
                 filter_vals: tuple = (), filter_dis: tuple = (),
                 richness_range: tuple | None = None,
                 batch_filters: tuple = (), batch_filters_combine: str = "AND",
                 batch_min_n: int = 0) -> np.ndarray:
    """Boolean keep-mask over the cohort from a (column, values, diseases) spec.

    Same semantics as the dashboard's ``filter_controls``: an AND of the metadata
    column/value filter, the disease one-hot OR, and a richness range. Rows
    align with counts / b_n.

    ``batch_filters`` is a ``tuple[tuple[str, tuple[str, ...]], ...]`` of
    (column, values) pairs, combined via ``batch_filters_combine`` ("AND" = a
    batch must have >=1 sample matching EVERY filter's values; "OR" = ANY one
    filter is enough; disease columns matched via one-hot) — mirroring
    :func:`app.batch_level_mask` for the model-overlay tabs.
    """
    md = bundle["metadata"]
    keep = np.ones(len(md), dtype=bool)
    if batch_min_n and batch_min_n > 0 and "batch_idx" in md.columns:
        cnt = md["batch_idx"].astype(int).value_counts()
        eligible = set(cnt[cnt >= int(batch_min_n)].index)
        keep &= md["batch_idx"].astype(int).isin(eligible).values
    if filter_col and filter_col != "(none)" and filter_vals and filter_col in md.columns:
        keep &= md[filter_col].astype("string").fillna("NA").isin(
            set(filter_vals)).values
    if filter_dis and "disease" in md.columns:
        from . import io
        oh = io.multilabel_onehot(md["disease"])
        cols = [c for c in filter_dis if c in oh.columns]
        if cols:
            keep &= oh[cols].any(axis=1).values
    if richness_range is not None:
        rich = (bundle["dataset"].counts.numpy() > 0).sum(1)
        keep &= (rich >= richness_range[0]) & (rich <= richness_range[1])

    active = [(c, v) for c, v in (batch_filters or ())
             if c and c != "(none)" and c in md.columns and v]
    if active:
        from . import io
        per_filter = []
        for bf_col, bf_vals in active:
            if bf_col == "disease":
                oh = io.multilabel_onehot(md[bf_col])
                cols = [c for c in bf_vals if c in oh.columns]
                hit = (oh[cols].any(axis=1).values if cols
                       else np.zeros(len(md), dtype=bool))
            else:
                hit = md[bf_col].astype("string").fillna("NA").isin(set(bf_vals)).values
            eligible = set(md.loc[hit, "batch_idx"].astype(int)) if hit.any() else set()
            per_filter.append(md["batch_idx"].astype(int).isin(eligible).values)
        combined = (np.any(per_filter, axis=0) if batch_filters_combine == "OR"
                   else np.all(per_filter, axis=0))
        keep &= combined
    return keep


# ── pooled real / generated counts (cached; numpy is picklable) ────────────────
@st.cache_data(show_spinner="Sampling real cohort…")
def real_pooled(ref_run: str, batch_ids: tuple[int, ...], cap: int,
                seed: int = 0, filter_col: str = "(none)",
                filter_vals: tuple = (), filter_dis: tuple = (),
                richness_range: tuple | None = None,
                batch_filters: tuple = (),
                batch_filters_combine: str = "AND",
                batch_min_n: int = 0
                ) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Real counts pooled over `batch_ids` (cap per batch) + per-sample batch label.

    An optional metadata filter (column/values + disease one-hot) restricts which
    real samples are eligible per batch — the same spec is given to ``gen_pooled``
    so the generated per-batch counts match the filtered real ones.
    """
    _, bundle = _bundle(ref_run)
    counts = bundle["dataset"].counts.numpy()
    b = bundle["b_n"].numpy()
    mask = _cohort_mask(bundle, filter_col, filter_vals, filter_dis,
                        richness_range, batch_filters, batch_filters_combine, batch_min_n)
    md = bundle["metadata"]
    idx2lab = (md.groupby("batch_idx")["batch_label"].first().to_dict()
               if "batch_label" in md.columns else {})
    rng = np.random.default_rng(seed)
    blocks, labels, taxa = [], [], list(bundle["taxa"])
    for bid in batch_ids:
        rows = np.where((b == bid) & mask)[0]
        if len(rows) > cap:
            rows = rng.choice(rows, cap, replace=False)
        blocks.append(counts[rows])
        labels += [str(idx2lab.get(int(bid), bid))] * len(rows)
    real = np.concatenate(blocks) if blocks else np.zeros((0, len(taxa)))
    return real, np.asarray(labels), taxa


@st.cache_data(show_spinner=False)
def real_meta_pooled(ref_run: str, batch_ids: tuple[int, ...], cap: int,
                     seed: int = 0, filter_col: str = "(none)",
                     filter_vals: tuple = (), filter_dis: tuple = (),
                     richness_range: tuple | None = None,
                     batch_filters: tuple = (),
                     batch_filters_combine: str = "AND",
                     batch_min_n: int = 0):
    """Per-sample metadata of the real samples :func:`real_pooled` returns, same order.

    Reproduces real_pooled's exact (seeded) per-batch row selection, so the returned
    rows align positionally with its counts — letting the Beta tab colour real points
    by any metadata column (batch / disease / country / …).
    """
    _, bundle = _bundle(ref_run)
    b = bundle["b_n"].numpy()
    mask = _cohort_mask(bundle, filter_col, filter_vals, filter_dis,
                        richness_range, batch_filters, batch_filters_combine, batch_min_n)
    md = bundle["metadata"].reset_index(drop=True)
    rng = np.random.default_rng(seed)
    sel = []
    for bid in batch_ids:
        rows = np.where((b == bid) & mask)[0]
        if len(rows) > cap:
            rows = rng.choice(rows, cap, replace=False)
        sel.append(rows)
    sel = np.concatenate(sel) if sel else np.array([], dtype=int)
    return md.iloc[sel].reset_index(drop=True)


@st.cache_data(show_spinner="Generating samples…")
def gen_pooled(run: str, ref_run: str, batch_ids: tuple[int, ...], cap: int,
               seed: int = 0, apply_gate: bool = True, filter_col: str = "(none)",
               filter_vals: tuple = (), filter_dis: tuple = (),
               richness_range: tuple | None = None,
               batch_filters: tuple = (),
               batch_filters_combine: str = "AND",
               batch_min_n: int = 0) -> np.ndarray:
    """Generated counts pooled over `batch_ids`, matched to real per-batch counts.

    `apply_gate=False` skips the per-taxon hurdle gate (every model accepts the
    kwarg for interface parity, see treevae.loader.build_model) — useful to see
    how much of the zero-structure fidelity comes from the gate vs the decoder.
    The optional metadata filter matches the per-batch generated count to the
    number of *filtered* real samples in that batch (see ``real_pooled``).
    """
    import torch
    model, _ = _model(run, ref_run)
    _, bundle = _bundle(ref_run)
    counts_all, b_all = bundle["dataset"].counts, bundle["b_n"]
    s_all = bundle["dataset"].s_n
    b = b_all.numpy()
    mask = _cohort_mask(bundle, filter_col, filter_vals, filter_dis,
                        richness_range, batch_filters, batch_filters_combine, batch_min_n)
    blocks = []
    with torch.no_grad():
        for bid in batch_ids:
            n = min(int(((b == bid) & mask).sum()), cap)
            if n == 0:
                continue
            _, gc = model.generate(int(bid), n, mode="vamp",
                                   vamp_counts=counts_all, vamp_b=b_all,
                                   vamp_s=s_all,
                                   return_counts=True, apply_gate=apply_gate)
            blocks.append(gc.cpu().numpy())
    return np.concatenate(blocks) if blocks else np.zeros((0, bundle["K"]))


@st.cache_data(show_spinner=False)
def gen_batch_labels(ref_run: str, batch_ids: tuple[int, ...], cap: int,
                     seed: int = 0, filter_col: str = "(none)",
                     filter_vals: tuple = (), filter_dis: tuple = (),
                     richness_range: tuple | None = None,
                     batch_filters: tuple = (),
                     batch_filters_combine: str = "AND",
                     batch_min_n: int = 0) -> np.ndarray:
    """Per-sample batch label of the samples :func:`gen_pooled` returns, same order.

    Generation is batch-conditional, so each generated sample carries the learned
    effect of the batch it was drawn for — this lets the Beta tab colour generated
    points by batch and *show* that the batch structure is reproduced. The per-batch
    count is deterministic (= min(filtered-real-in-batch, cap)), so no RNG is needed.
    """
    _, bundle = _bundle(ref_run)
    b = bundle["b_n"].numpy()
    mask = _cohort_mask(bundle, filter_col, filter_vals, filter_dis,
                        richness_range, batch_filters, batch_filters_combine, batch_min_n)
    md = bundle["metadata"]
    idx2lab = (md.groupby("batch_idx")["batch_label"].first().to_dict()
               if "batch_label" in md.columns else {})
    labels = []
    for bid in batch_ids:
        n = min(int(((b == bid) & mask).sum()), cap)
        if n == 0:
            continue
        labels += [str(idx2lab.get(int(bid), bid))] * n
    return np.asarray(labels)


def counts_to_props(counts: np.ndarray) -> np.ndarray:
    counts = np.asarray(counts, dtype=float)
    tot = counts.sum(1, keepdims=True)
    return np.divide(counts, tot, out=np.zeros_like(counts), where=tot > 0)


# ── estimated u / z latents (real vs generated) ────────────────────────────────
# dm_tree/dm_flat (TreeDMVAE/FlatDMVAE) subclass the tree/flat VAE models and only
# override the decoder head — encode_u/_apply_uz are inherited unchanged, so
# they have the exact same u/z latent pair. MB-GAN has no encoder at all.
LATENT_MODELS = ("tree", "flat", "dm_tree", "dm_flat")


def latent_supported(model_type: str) -> bool:
    """True for model families with a u/z latent (Tree/Flat VAE + their DM
    variants); MB-GAN has no encoder-side latent to estimate."""
    return model_type in LATENT_MODELS


def _selected_rows(bundle, batch_ids, cap, seed, filter_col, filter_vals, filter_dis,
                   richness_range, batch_filters, batch_filters_combine,
                   batch_min_n):
    """Concatenated cohort row indices: up to ``cap`` rows per batch (seeded),
    after the metadata filter — mirrors ``real_pooled``'s selection so the real and
    generated latents align row-for-row with the rest of the dashboard."""
    b = bundle["b_n"].numpy()
    mask = _cohort_mask(bundle, filter_col, filter_vals, filter_dis,
                        richness_range, batch_filters, batch_filters_combine, batch_min_n)
    rng = np.random.default_rng(seed)
    sel = []
    for bid in batch_ids:
        rows = np.where((b == bid) & mask)[0]
        if len(rows) > cap:
            rows = rng.choice(rows, cap, replace=False)
        sel.append(rows)
    return np.concatenate(sel) if sel else np.array([], dtype=int)


def _encode_uz(model, counts_np, b_np, s_np):
    """Estimated (u, z) for a batch of counts under covariates (b, s).

    u = posterior-mean encoder latent (sample-unaware state); z = u + uz(u, s) the
    target(disease)-aware latent (= u when the model has no label module). Running
    the *same* encoder on real and on generated counts is what makes both
    'estimated' and directly comparable.
    """
    import torch
    with torch.no_grad():
        c = torch.as_tensor(np.asarray(counts_np), dtype=torch.float32)
        b = torch.as_tensor(np.asarray(b_np),      dtype=torch.long)
        s = torch.as_tensor(np.asarray(s_np),      dtype=torch.long)
        u = model.encode_u(c, b, s)
        z = model._apply_uz(u, s)
    return u.cpu().numpy(), z.cpu().numpy()


@st.cache_data(show_spinner="Encoding real samples → u/z…")
def latent_real(run: str, ref_run: str, batch_ids: tuple[int, ...], cap: int,
                seed: int = 0, filter_col: str = "(none)",
                filter_vals: tuple = (), filter_dis: tuple = (),
                richness_range: tuple | None = None,
                batch_filters: tuple = (),
                batch_filters_combine: str = "AND",
                batch_min_n: int = 0):
    """Estimated (u, z) latents of real samples + their aligned metadata.

    Returns (u, z, meta_df); meta_df rows align with u/z so the page can colour by
    batch / disease / any metadata column.
    """
    model, mt = _model(run, ref_run)
    if not latent_supported(mt):
        raise ValueError(f"model_type {mt!r} has no u/z latent (MB-GAN only)")
    _, bundle = _bundle(ref_run)
    rows = _selected_rows(bundle, batch_ids, cap, seed, filter_col, filter_vals,
                          filter_dis, richness_range, batch_filters,
                          batch_filters_combine, batch_min_n)
    if len(rows) == 0:
        L = int(model.latent_dim)
        return np.zeros((0, L)), np.zeros((0, L)), bundle["metadata"].iloc[[]].copy()
    counts = bundle["dataset"].counts.numpy()[rows]
    b = bundle["b_n"].numpy()[rows]
    s = bundle["dataset"].s_n.numpy()[rows]
    u, z = _encode_uz(model, counts, b, s)
    md = bundle["metadata"].reset_index(drop=True).iloc[rows].reset_index(drop=True)
    return u, z, md


@st.cache_data(show_spinner="Generating + encoding → u/z…")
def latent_gen(run: str, ref_run: str, batch_ids: tuple[int, ...], cap: int,
               seed: int = 0, mode: str = "vamp", filter_col: str = "(none)",
               filter_vals: tuple = (), filter_dis: tuple = (),
               richness_range: tuple | None = None,
               batch_filters: tuple = (),
               batch_filters_combine: str = "AND",
               batch_min_n: int = 0):
    """Estimated (u, z) of GENERATED samples, covariate-matched to the real ones.

    Per batch, generate as many samples as the matched real selection and assign
    them the SAME (batch, disease) as those real samples, then run the encoder on
    the *generated* counts → estimated (u, z). Because the covariates match real,
    the real↔generated overlay isolates generation fidelity in latent space (not a
    covariate shift). ``mode`` is 'vamp' (seed u by encoding real samples) or
    'prior' (u ~ N(0, I)).
    """
    import torch
    model, mt = _model(run, ref_run)
    if not latent_supported(mt):
        raise ValueError(f"model_type {mt!r} has no u/z latent (MB-GAN only)")
    _, bundle = _bundle(ref_run)
    counts_all, b_all = bundle["dataset"].counts, bundle["b_n"]
    s_all = bundle["dataset"].s_n
    b_np, s_np = b_all.numpy(), s_all.numpy()
    rows = _selected_rows(bundle, batch_ids, cap, seed, filter_col, filter_vals,
                          filter_dis, richness_range, batch_filters,
                          batch_filters_combine, batch_min_n)
    u_blocks, z_blocks, sel = [], [], []
    with torch.no_grad():
        for bid in batch_ids:
            rb = rows[b_np[rows] == bid]
            n = len(rb)
            if n == 0:
                continue
            s_b = s_np[rb]                              # match real disease mix
            _, gc = model.generate(int(bid), n, mode=mode, vamp_counts=counts_all,
                                   vamp_b=b_all, vamp_s=s_all, return_counts=True)
            u_g, z_g = _encode_uz(model, gc.cpu().numpy(),
                                  np.full(n, int(bid)), s_b)
            u_blocks.append(u_g); z_blocks.append(z_g); sel.append(rb)
    if not u_blocks:
        L = int(model.latent_dim)
        return np.zeros((0, L)), np.zeros((0, L)), bundle["metadata"].iloc[[]].copy()
    md = bundle["metadata"].reset_index(drop=True).iloc[np.concatenate(sel)].reset_index(drop=True)
    return np.vstack(u_blocks), np.vstack(z_blocks), md
