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
        "dm_tree": "DirTree-MN", "dm_flat": "Dir-MN",
        "flat_pln": "FlatPLN", "tree_ln": "TreeLN",
        "ltn_mn": "LTN-MN", "ltn_paper": "PaperLTN",
        # "paper mix" row — direct psi-space latent, linear mean, explicit
        # covariance, variational. ln_paper/dm_paper are the same classes on
        # stick-breaking (tree-free) masks.
        "ln_paper": "PaperLN", "dtm_paper": "PaperDTM", "dm_paper": "PaperDM",
        # conjugate / blocked-Gibbs row — no network anywhere.
        "ltn_pg": "LTN-Gibbs", "ln_pg": "LN-Gibbs",
        "dtm_gibbs": "DTM-Gibbs", "dm_gibbs": "DM-Gibbs"}
COLOR = {"tree": "#2ca02c", "flat": "#d62728", "mbgan": "#9467bd",
         "dm_tree": "#1f77b4", "dm_flat": "#ff7f0e",
         "flat_pln": "#7f7f7f", "tree_ln": "#17becf",
         "ltn_mn": "#bcbd22", "ltn_paper": "#111827",
         "ln_paper": "#4b5563", "dtm_paper": "#0e7490", "dm_paper": "#b45309",
         "ltn_pg": "#7c3aed", "ln_pg": "#a78bfa",
         "dtm_gibbs": "#0891b2", "dm_gibbs": "#ea580c"}
REAL_COLOR = "#3b75af"

#: Model families deliberately kept OUT of the dashboard comparison set. TaxaPLN
#: (PLN-Tree) is architecturally independent of everything else here -- taxonomic
#: RANK levels rather than the binary tree-ratio decomposition, its own GRU ladder
#: posterior, and no `uz_type`/`sample_wait`/`encode()` -- so it never shared an
#: axis with the inference x likelihood zoo and is not part of the comparison.
#: Filtered at DISCOVERY (find_model_runs) so it cannot reappear on any page.
#: The source (treevae/plntree.py) and its configs are left in place; nothing was
#: deleted, and removing this tuple restores it.
EXCLUDED_MODEL_TYPES = ("taxapln", "taxapln_zi")


def _fresh_treevae_loader():
    """Return the local treevae.loader module, reloaded for long-lived dashboards.

    Streamlit reruns this app in a persistent Python process. When a new model type
    is added while the dashboard is open, ``treevae.loader.build_model`` can stay
    stuck on the old in-memory dispatcher and reject fresh checkpoints, even though
    the source on disk supports them. Refresh the model implementation modules
    first too, because ``reload(treevae.loader)`` otherwise reuses already-loaded
    dependencies such as ``treevae.model``.
    """
    import importlib

    modules = (
        # top-level dependency of treevae.model (make_uz etc.) -- must be
        # reloaded FIRST, since `from components import make_uz` in an
        # already-reloaded treevae.model would otherwise just re-fetch
        # whatever's still cached in sys.modules['components'].
        "components",
        "treevae.model",
        "treevae.dm",
        "treevae.plntree",
        "treevae.flatpln",
        "treevae.treeln",
        "treevae.ltnmn",
        "treevae.ltnpaper",
        "treevae.ltn_pg",
        "treevae.dm_gibbs",
        "treevae.gibbs_common",
        "treevae.dm_paper",
        "treevae.dtmm",
        "treevae.loader",
    )
    reloaded = {}
    for name in modules:
        module = importlib.import_module(name)
        reloaded[name] = importlib.reload(module)
    return reloaded["treevae.loader"]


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


def dedup_tag(run: dict) -> str:
    """'1 obs/subj' if this run was trained one_per_subject, else ''.

    Dedup twins deliberately share the SAME cohort bucket as their
    full-cohort counterpart (one_per_subject is excluded from
    _COHORT_SIG_KEYS -- see its docstring), so they sit side by side in every
    picker with nothing else to distinguish them at a glance. Fidelity can
    differ substantially between the two, so silently mixing them into one
    comparison is an easy, consequential mistake.
    """
    return "1 obs/subj" if run.get("one_per_subject") else ""


# ── discovery ──────────────────────────────────────────────────────────────────
# config fields that determine WHICH samples/taxa/batches end up in a
# build_dataset()/load_and_preprocess() bundle — i.e. the cohort-building
# recipe. Deliberately excludes things like `seed` (only affects count-
# sampling randomness, not which taxa/studies are selected) or model/training
# hyperparameters. Two runs sharing this signature are guaranteed to share the
# same taxa set AND batch encoding, so their batch indices/embeddings are
# interchangeable; matching K alone is NOT enough — two different cohorts can
# coincidentally have the same taxa COUNT while having completely different
# studies/batches underneath (discovered via this repo's own runs: several
# K=130 checkpoints have n_batches of 13, 55, 58, and 101 respectively).
_COHORT_SIG_KEYS = (
    "data_dir", "tree_path", "body_site", "min_prevalence",
    "min_study_participants", "exclude_studies", "include_studies",
    "batch_col", "min_level",
    # NOTE: label_col is deliberately EXCLUDED -- it selects which covariate
    # becomes s_n (the model's conditioning target), not which samples/taxa/
    # batches are retained (row_filter_diseases/batch_presence_filters, both
    # already independent of label_col -- see src/dataset.py's
    # cohort_filter_mask), so two runs differing only in label_col share the
    # identical b_n encoding and ARE safe to overlay for any batch-conditioned
    # comparison (alpha/beta/sparsity/C2ST-real). s_n's MEANING still differs
    # per run (index 0 = "healthy" for a disease-labeled run vs "adult" for an
    # age-labeled one) -- callers doing label-CONDITIONED generation (e.g. a
    # "match real disease mix" mode) must not assume s_n is comparable across
    # runs in the same group; see find_model_runs()'s per-run "label_col"
    # field for that distinction instead (surfaced in the model picker).
    "batch_presence_filters", "batch_presence_combine",
    "batch_presence_min_n", "batch_presence_min_n_scope", "batch_presence_order",
    "row_filter_col", "row_filter_vals", "row_filter_diseases",
    "one_per_subject", "subject_col", "dedup_seed", "dedup_before_cohort_filter",
)


# defaults for keys that loader.py's build_dataset() call fills in when a
# config omits them — MUST mirror those defaults exactly, otherwise two
# configs that resolve to the identical cohort (one omitting a key, one
# spelling out its default value) hash to different signatures and the
# dashboard spuriously treats them as different cohorts (e.g. a TaxaPLN
# config that writes "min_level": "phylum" explicitly vs. a DM/MB-GAN
# sibling config that omits it and relies on the same "phylum" default).
_COHORT_SIG_DEFAULTS = {
    "min_study_participants": 0,
    "batch_col": "study_name",
    "label_col": "disease",
    "min_level": "phylum",
    "batch_presence_combine": "AND",
    "batch_presence_min_n": 0,
    "batch_presence_min_n_scope": "all",
    "batch_presence_order": "after_prevalence",
    "one_per_subject": False,
    "subject_col": "subject_id",
    "dedup_seed": 0,
    "dedup_before_cohort_filter": False,
}


def _cohort_signature(cfg: dict) -> str:
    """Stable short hash of ``cfg``'s cohort-defining fields (see
    ``_COHORT_SIG_KEYS``)."""
    import hashlib
    import json
    sig = {k: cfg.get(k, _COHORT_SIG_DEFAULTS.get(k)) for k in _COHORT_SIG_KEYS}
    blob = json.dumps(sig, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


_ORDER_TXT = {
    "before_prevalence": "before the 15% prevalence filter (fewer, disease-heavy "
                          "studies set which taxa clear the cut)",
    "after_prevalence": "after the standard-cohort prevalence filter (taxa fixed "
                         "first, studies restricted second)",
}


_ORDER_SHORT = {
    "before_prevalence": "15% prevalence after cohort filtering",
    "after_prevalence": "15% prevalence before cohort filtering",
}


def _join_vals(vals) -> str:
    vals = [str(v) for v in (vals or [])]
    if not vals:
        return ""
    if len(vals) == 1:
        return vals[0]
    if len(vals) == 2:
        return " and ".join(vals)
    return ", ".join(vals[:-1]) + f", and {vals[-1]}"


def _disease_phrase(vals) -> str:
    vals = [str(v) for v in (vals or [])]
    if vals == ["healthy"]:
        return "healthy-only"
    return f"{'/'.join(vals)} cohort" if vals else ""


def _sample_kind(vals) -> str:
    vals = [str(v) for v in (vals or [])]
    if vals == ["healthy"]:
        return "healthy"
    return _disease_phrase(vals) or "retained"


def cohort_note(run: dict) -> str:
    """One-sentence, human-readable explanation of what makes this cohort's
    sample/taxa/batch set different from the standard cohort — same spirit as
    the cMD-vs-HMC distinction in CLAUDE.md, but for the finer-grained cohort
    variants that can share a source/K/n_batches display label (see
    ``model_comparison_controls`` in app.py, which shows this under the
    Cohort picker)."""
    if run.get("source") == "hmc":
        return ("HMC cohort: 16S genus-level taxa, batched by BioProject "
                "(`project`), pruned/matched against the MetaPhlAn3 tree to genus.")

    parts = []
    row_diseases = run.get("row_filter_diseases") or []
    if row_diseases:
        dphrase = _disease_phrase(row_diseases)
        if dphrase:
            parts.append(f"Rows are restricted to {dphrase} samples.")
    bp = run.get("batch_presence_filters")
    if bp:
        conds = "; ".join(
            f"{f.get('col')} ∈ {{{', '.join(f.get('vals', []))}}}" for f in bp)
        combine = run.get("batch_presence_combine", "AND")
        min_n = run.get("batch_presence_min_n")
        order_txt = _ORDER_TXT.get(run.get("batch_presence_order"),
                                    run.get("batch_presence_order"))
        parts.append(
            f"Studies restricted to batches with ≥{min_n} samples matching "
            f"{conds} ({combine}), applied {order_txt}.")
    elif run.get("batch_presence_min_n"):
        scope = run.get("batch_presence_min_n_scope", "all")
        sample_kind = _sample_kind(row_diseases) if scope == "filtered" else "total"
        parts.append(
            f"Studies must have ≥{run.get('batch_presence_min_n')} {sample_kind} samples.")
    order = run.get("batch_presence_order")
    if order:
        parts.append(_ORDER_SHORT.get(order, f"prevalence order: {order}") + ".")
    rf_col = run.get("row_filter_col")
    if rf_col:
        vals = run.get("row_filter_vals") or []
        parts.append(f"Rows also keep {rf_col} = {_join_vals(vals)}.")
    if run.get("one_per_subject"):
        when = ("before cohort/prevalence filters"
                if run.get("dedup_before_cohort_filter") else
                "after cohort filters and before prevalence")
        parts.append(f"Uses one seeded random observation per subject_id ({when}).")
    inc = run.get("include_studies")
    if inc:
        parts.append(f"Restricted to {len(inc)} named studies: {', '.join(inc)}.")
    exc = run.get("exclude_studies")
    if exc:
        parts.append(f"Also excludes: {', '.join(exc)}.")
    bcol = run.get("batch_col", "study_name")
    if bcol != "study_name":
        parts.append(f"Batched by `{bcol}` instead of study.")
    if run.get("min_level"):
        parts.append(f"PLN-Tree rank-level cohort (min_level={run['min_level']}).")
    msp = run.get("min_study_participants")
    if msp is not None and msp not in (0, 50):
        parts.append(f"min_study_participants={msp} (standard cohort uses 50).")
    if not parts:
        parts.append(
            "Standard cMD cohort: stool samples, studies with ≥50 "
            "participants, 15% global prevalence filter, batched by study, "
            "disease label.")
    return " ".join(parts)


def cohort_tag(run: dict) -> str:
    """A few-word tag distinguishing this cohort, short enough to append right
    onto the Cohort selectbox's own option label (the popup list only ever
    shows the label — it can't render ``cohort_note``'s full sentence until
    *after* something is picked), same idea as the existing 'cmd'/'hmc'
    prefix but for the finer-grained variants that share one of those."""
    if run.get("source") == "hmc":
        return "HMC genus-level"

    tags = []
    row_diseases = run.get("row_filter_diseases") or []
    dphrase = _disease_phrase(row_diseases)
    bp = run.get("batch_presence_filters")
    if bp:
        diseases = "/".join(v for f in bp for v in f.get("vals", []))
        order = {"before_prevalence": "before-prevalence",
                  "after_prevalence": "after-prevalence"}.get(
            run.get("batch_presence_order"), run.get("batch_presence_order"))
        tags.append(f"{diseases} batches, {order}")
    elif run.get("batch_presence_min_n"):
        scope = run.get("batch_presence_min_n_scope", "all")
        sample_kind = _sample_kind(row_diseases) if scope == "filtered" else "samples"
        if dphrase:
            tags.append(dphrase)
        tags.append(f"≥{run.get('batch_presence_min_n')} {sample_kind} samples/study")
    elif dphrase:
        tags.append(dphrase)
    order = run.get("batch_presence_order")
    if order:
        tags.append(_ORDER_SHORT.get(order, order))
    if run.get("row_filter_col"):
        tags.append("nonnewborn rows only")
    if run.get("one_per_subject"):
        tags.append("one obs/subject")
    inc = run.get("include_studies")
    if inc:
        tags.append(f"{len(inc)} studies only")
    exc = run.get("exclude_studies")
    if exc:
        tags.append(f"excl. {len(exc)} studies")
    bcol = run.get("batch_col", "study_name")
    if bcol != "study_name":
        tags.append(f"batched by {bcol}")
    if run.get("min_level"):
        tags.append(f"PLN-Tree (min_level={run['min_level']})")
    msp = run.get("min_study_participants")
    if msp is not None and msp not in (0, 50):
        tags.append(f"min_participants={msp}")
    return ", ".join(tags) if tags else "standard cohort"


@st.cache_data(show_spinner=False)
def find_model_runs(_outputs: str = str(OUTPUTS_DIR)) -> list[dict]:
    """Every run dir under outputs/ with a best_model.pt, with a cheap header read.

    Returns dicts: name (rel path), path, model_type, K, n_batches, source (loader),
    label_col / batch_col, cohort_sig, trained_at (formatted mtime of
    best_model.pt — the checkpoint is written when training finishes, so this
    is "when trained") — enough to group comparable cohorts in the UI.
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
        if ck.get("model_type") in EXCLUDED_MODEL_TYPES:
            continue
        mtime = ckpt.stat().st_mtime
        out.append(dict(
            name=str(ckpt.parent.relative_to(root)),
            path=str(ckpt.parent),
            model_type=ck.get("model_type", "tree"),
            K=int(ck.get("K", -1)),
            n_batches=int(ck.get("n_batches", -1)),
            source=cfg.get("loader", "cmd"),
            # batch_col IS the modelled covariate s_n. label_col is a PHENOTYPE
            # carried for evaluation/colouring only -- no model conditions on it.
            label_col=cfg.get("label_col", "disease"),
            batch_col=cfg.get("batch_col", "study_name"),
            unconditional=bool(cfg.get("unconditional_sn", False))
                          or int(ck.get("n_levels", ck.get("n_batches", 2)) or 2) <= 1,
            loss_mode=cfg.get("loss_mode", "-"),
            uz_type=cfg.get("uz_type", "-"),
            sample_mode=cfg.get("sample_mode", "-"),
            # zero-inflation gate (CLAUDE.md's "Zero-inflation gate" section);
            # `hurdle_gate` is a legacy alias for the same config key.
            zero_inflated=bool(cfg.get("zero_inflated", cfg.get("hurdle_gate", False))),
            zi_mode=cfg.get("zi_mode", "per_sample"),
            cohort_sig=_cohort_signature(cfg),
            mtime=mtime,
            trained_at=datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M"),
            # extra cohort-defining fields, kept only for cohort_note()'s benefit
            # (NOT part of _cohort_signature's identity check above — that's what
            # decides which runs can share batch indices; this is purely cosmetic).
            min_level=cfg.get("min_level"),
            min_study_participants=cfg.get("min_study_participants", 50),
            include_studies=cfg.get("include_studies") or [],
            exclude_studies=cfg.get("exclude_studies") or [],
            batch_presence_filters=cfg.get("batch_presence_filters") or [],
            batch_presence_combine=cfg.get("batch_presence_combine", "AND"),
            batch_presence_min_n=cfg.get("batch_presence_min_n"),
            batch_presence_min_n_scope=cfg.get("batch_presence_min_n_scope", "all"),
            batch_presence_order=cfg.get("batch_presence_order"),
            row_filter_col=cfg.get("row_filter_col"),
            row_filter_vals=cfg.get("row_filter_vals") or [],
            row_filter_diseases=cfg.get("row_filter_diseases") or [],
            one_per_subject=cfg.get("one_per_subject", False),
            subject_col=cfg.get("subject_col", "subject_id"),
            dedup_seed=cfg.get("dedup_seed", 0),
            dedup_before_cohort_filter=cfg.get("dedup_before_cohort_filter", False),
            # pre-rewrite dual-covariate zoo (decoder_type x batch_mode grid,
            # archive/batch_second_step/ per CLAUDE.md) -- current gen_configs.py
            # NEVER sets either key, so their presence is a cheap, reliable
            # marker. These checkpoints load fine as pickles but current
            # loader.build_model can't reconstruct them (different state_dict
            # shapes entirely -- confirmed via the "checkpoint mismatch beyond
            # pz_scale" skips), so every model in an all-legacy cohort would
            # fail one at a time if not filtered out up front.
            legacy_incompatible=("decoder_type" in cfg or "batch_mode" in cfg),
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


def run_K(ref_run: str) -> int | None:
    """The taxa count K of a run path (e.g. for sizing the C2ST MLP's input
    dimension), or None if not found."""
    for r in find_model_runs():
        if r["path"] == ref_run:
            return r["K"]
    return None


# ── bundle / model construction (heavy, cached as resources) ───────────────────
@st.cache_resource(show_spinner="Building data + tree bundle from checkpoint…")
def _bundle(ref_run: str):
    import torch
    loader = _fresh_treevae_loader()
    ck = torch.load(f"{ref_run}/best_model.pt", map_location="cpu", weights_only=False)
    bundle = loader.load_bundle(ck["config"], ROOT)
    return ck, bundle


@st.cache_resource(show_spinner="Loading model checkpoint…")
def _model(run: str, ref_run: str):
    import torch
    loader = _fresh_treevae_loader()
    ck = torch.load(f"{run}/best_model.pt", map_location="cpu", weights_only=False)
    _, bundle = _bundle(ref_run)
    # K alone doesn't guarantee compatibility — two different cohorts can
    # coincidentally land on the same taxa count with a totally different
    # batch encoding underneath (see app.py's model_comparison_controls,
    # which groups by a full cohort signature for exactly this reason). Catch
    # both here too as a runtime safety net, since a mismatched n_batches
    # means `generate()` would index into the wrong (or out-of-range) batch
    # embedding for this model, silently or with a confusing IndexError.
    if int(ck["K"]) != int(bundle["K"]) or int(ck.get("n_batches", -1)) != int(bundle["n_batches"]):
        raise ValueError(
            f"{run} has K={ck['K']}/n_batches={ck.get('n_batches')} but the "
            f"reference cohort has K={bundle['K']}/n_batches={bundle['n_batches']}. "
            "The model picker groups runs by a full cohort signature so this "
            "shouldn't be reachable from a fresh model list — if you just "
            "(re)trained this run, click **🔄 Rescan checkpoints** above to "
            "refresh the cached run list, then reselect. If it persists after "
            "rescanning, they're genuinely different cohorts and can't be "
            "compared together.")
    model = loader.build_model(ck, bundle, torch.device("cpu"))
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
                 batch_min_n: int = 0, one_per_subject: bool = False,
                 dedup_seed: int = 0) -> np.ndarray:
    """Boolean keep-mask over the cohort from a (column, values, diseases) spec.

    Same semantics as the dashboard's ``filter_controls``: an AND of the metadata
    column/value filter, the disease one-hot OR, and a richness range. Rows
    align with counts / b_n.

    ``batch_filters`` is a ``tuple[tuple[str, tuple[str, ...]], ...]`` of
    (column, values) pairs, combined via ``batch_filters_combine`` ("AND" = a
    batch must have >=1 sample matching EVERY filter's values; "OR" = ANY one
    filter is enough; disease columns matched via one-hot) — mirroring
    :func:`app.batch_level_mask` for the model-overlay tabs.

    ``one_per_subject`` thins the survivors to one seeded-random observation per
    (batch, subject) — applied LAST, within the filtered cohort. Because every
    generation path sizes its per-batch draw off this same mask, the generated
    sample follows the deduplicated real counts automatically.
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

    if one_per_subject:
        from . import io
        keep = io.one_per_subject_keep(
            md, keep, batch_col=("batch_idx" if "batch_idx" in md.columns else None),
            seed=dedup_seed)
    return keep


# ── pooled real / generated counts (cached; numpy is picklable) ────────────────
@st.cache_data(show_spinner="Sampling real cohort…")
def real_pooled(ref_run: str, batch_ids: tuple[int, ...], cap: int,
                seed: int = 0, filter_col: str = "(none)",
                filter_vals: tuple = (), filter_dis: tuple = (),
                richness_range: tuple | None = None,
                batch_filters: tuple = (),
                batch_filters_combine: str = "AND",
                batch_min_n: int = 0, one_per_subject: bool = False,
                dedup_seed: int = 0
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
                        richness_range, batch_filters, batch_filters_combine,
                        batch_min_n, one_per_subject, dedup_seed)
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
                     batch_min_n: int = 0, one_per_subject: bool = False,
                     dedup_seed: int = 0):
    """Per-sample metadata of the real samples :func:`real_pooled` returns, same order.

    Reproduces real_pooled's exact (seeded) per-batch row selection, so the returned
    rows align positionally with its counts — letting the Beta tab colour real points
    by any metadata column (batch / disease / country / …).
    """
    _, bundle = _bundle(ref_run)
    b = bundle["b_n"].numpy()
    mask = _cohort_mask(bundle, filter_col, filter_vals, filter_dis,
                        richness_range, batch_filters, batch_filters_combine,
                        batch_min_n, one_per_subject, dedup_seed)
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
               batch_min_n: int = 0, one_per_subject: bool = False,
               dedup_seed: int = 0) -> np.ndarray:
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
    b = b_all.numpy()
    mask = _cohort_mask(bundle, filter_col, filter_vals, filter_dis,
                        richness_range, batch_filters, batch_filters_combine,
                        batch_min_n, one_per_subject, dedup_seed)
    blocks = []
    with torch.no_grad():
        for bid in batch_ids:
            n = min(int(((b == bid) & mask).sum()), cap)
            if n == 0:
                continue
            _, gc = model.generate(int(bid), n, mode="vamp",
                                   vamp_counts=counts_all, vamp_s=b_all,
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
                     batch_min_n: int = 0, one_per_subject: bool = False,
                     dedup_seed: int = 0) -> np.ndarray:
    """Per-sample batch label of the samples :func:`gen_pooled` returns, same order.

    Generation is batch-conditional, so each generated sample carries the learned
    effect of the batch it was drawn for — this lets the Beta tab colour generated
    points by batch and *show* that the batch structure is reproduced. The per-batch
    count is deterministic (= min(filtered-real-in-batch, cap)), so no RNG is needed.
    """
    _, bundle = _bundle(ref_run)
    b = bundle["b_n"].numpy()
    mask = _cohort_mask(bundle, filter_col, filter_vals, filter_dis,
                        richness_range, batch_filters, batch_filters_combine,
                        batch_min_n, one_per_subject, dedup_seed)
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
# dm_tree/dm_flat (TreeDMVAE/FlatDMVAE) and tree_ln/ltn_mn (TreeLN/LTNMultinomial)
# all subclass TreeRatioVAE/FlatVAE and only override the likelihood head —
# encode_u/_apply_uz are inherited unchanged, so they have the exact same u/z
# latents. ltn_paper (PaperLTN) is its own nn.Module but defines encode_u/
# _apply_uz itself, matching the additive psi = mu0 + cov_effect(s) + eps
# decomposition it already trains with. MB-GAN has no encoder-side latent.
# The paper-mix row shares PaperLTN's encoder + eps/batch-effect decomposition, so
# it exposes the same u/z latent. The GIBBS row deliberately does NOT: those models
# have no encoder at all -- psi is drawn per sample from its conditional, so there
# is no amortized u to estimate and no u->z residual to scale. They are excluded
# here rather than made to fake one, and the Latent page says so.
LATENT_MODELS = ("tree", "flat", "dm_tree", "dm_flat", "tree_ln", "ltn_mn",
                 "ltn_paper", "ln_paper", "dtm_paper", "dm_paper")

#: no encoder -> no u/z latent, but they DO generate and DO have a batch-free
#: view (draw at the pooled mean / pooled Beta), so they belong on every
#: generation page and on the Latent page's Batch-free tab.
GIBBS_MODELS = ("ltn_pg", "ln_pg", "dtm_gibbs", "dm_gibbs")


def latent_supported(model_type: str) -> bool:
    """True for model families with a u/z latent (Tree/Flat VAE + their DM/LN/
    LTN-MN variants, plus PaperLTN's own eps/batch-effect decomposition);
    MB-GAN has no encoder-side latent to estimate."""
    return model_type in LATENT_MODELS


# Models that do NOT implement generate() — they don't belong on the generation-
# comparison pages (Alpha/Beta/MMD²/C2ST/RDR). DTMM is a clustering model; use the
# Batch-free space page (co-clustering, signature taxa, batch-free reconstruction).
NON_GENERATOR_MODELS = ("dtmm",)


def generation_supported(model_type: str) -> bool:
    """False for models with no batch-conditional generate() (e.g. DTMM)."""
    return model_type not in NON_GENERATOR_MODELS


def _selected_rows(bundle, batch_ids, cap, seed, filter_col, filter_vals, filter_dis,
                   richness_range, batch_filters, batch_filters_combine,
                   batch_min_n, one_per_subject=False, dedup_seed=0):
    """Concatenated cohort row indices: up to ``cap`` rows per batch (seeded),
    after the metadata filter — mirrors ``real_pooled``'s selection so the real and
    generated latents align row-for-row with the rest of the dashboard."""
    b = bundle["b_n"].numpy()
    mask = _cohort_mask(bundle, filter_col, filter_vals, filter_dis,
                        richness_range, batch_filters, batch_filters_combine,
                        batch_min_n, one_per_subject, dedup_seed)
    rng = np.random.default_rng(seed)
    sel = []
    for bid in batch_ids:
        rows = np.where((b == bid) & mask)[0]
        if len(rows) > cap:
            rows = rng.choice(rows, cap, replace=False)
        sel.append(rows)
    return np.concatenate(sel) if sel else np.array([], dtype=int)


def _encode_uz(model, counts_np, s_np, eps_scale: float = 1.0):
    """Estimated (u, z) for a batch of counts under the covariate s (= the study).

    u = posterior-mean encoder latent, BATCH-CORRECTED by construction (the
    decoder never sees the covariate, so everything batch-specific has to travel
    through the residual); z = u + uz(u, s) is the batch-SPECIFIC latent (= u for
    an unconditional model).  Running the *same* encoder on real and on generated
    counts is what makes both 'estimated' and directly comparable.

    ``eps_scale`` (lambda) rescales the u->z residual at INFERENCE:

        eps = uz(u, s)          the learned batch effect
        z   = u + eps_scale*eps

    so 0 reproduces the batch-free latent EXACTLY (z == u, the same thing
    ``cov_free=True`` gives on the decode side), 1 is the trained model
    untouched, and >1 exaggerates the batch effect.  This is a VIEW knob, not a
    retrain: it cannot stand in for the training-time ``kl_z_weight``, which is
    baked into the weights.  The two answer different questions -- "how much does
    the batch effect this model learned move the latent?" versus "what would the
    model have learned under a different penalty?".
    """
    import torch
    with torch.no_grad():
        c = torch.as_tensor(np.asarray(counts_np), dtype=torch.float32)
        s = torch.as_tensor(np.asarray(s_np),      dtype=torch.long)
        u = model.encode_u(c, s)
        z = model._apply_uz(u, s)
        if eps_scale != 1.0:
            z = u + float(eps_scale) * (z - u)
    return u.cpu().numpy(), z.cpu().numpy()


@st.cache_data(show_spinner="Encoding real samples → u/z…")
def latent_real(run: str, ref_run: str, batch_ids: tuple[int, ...], cap: int,
                seed: int = 0, filter_col: str = "(none)",
                filter_vals: tuple = (), filter_dis: tuple = (),
                richness_range: tuple | None = None,
                batch_filters: tuple = (),
                batch_filters_combine: str = "AND",
                batch_min_n: int = 0, one_per_subject: bool = False,
                dedup_seed: int = 0,
                eps_scale: float = 1.0):
    """Estimated (u, z) latents of real samples + their aligned metadata.

    Returns (u, z, meta_df); meta_df rows align with u/z so the page can colour by
    batch / disease / any metadata column.

    ``eps_scale`` scales the u->z residual at inference — see :func:`_encode_uz`.
    It is a cache key, so moving the slider re-encodes rather than serving a
    stale cloud.
    """
    model, mt = _model(run, ref_run)
    if not latent_supported(mt):
        raise ValueError(f"model_type {mt!r} has no u/z latent")
    _, bundle = _bundle(ref_run)
    rows = _selected_rows(bundle, batch_ids, cap, seed, filter_col, filter_vals,
                          filter_dis, richness_range, batch_filters,
                          batch_filters_combine, batch_min_n,
                          one_per_subject, dedup_seed)
    if len(rows) == 0:
        L = int(model.latent_dim)
        return np.zeros((0, L)), np.zeros((0, L)), bundle["metadata"].iloc[[]].copy()
    counts = bundle["dataset"].counts.numpy()[rows]
    b = bundle["b_n"].numpy()[rows]
    u, z = _encode_uz(model, counts, b, eps_scale)
    md = bundle["metadata"].reset_index(drop=True).iloc[rows].reset_index(drop=True)
    return u, z, md


@st.cache_data(show_spinner="Generating + encoding → u/z…")
def latent_gen(run: str, ref_run: str, batch_ids: tuple[int, ...], cap: int,
               seed: int = 0, mode: str = "vamp", filter_col: str = "(none)",
               filter_vals: tuple = (), filter_dis: tuple = (),
               richness_range: tuple | None = None,
               batch_filters: tuple = (),
               batch_filters_combine: str = "AND",
               batch_min_n: int = 0, one_per_subject: bool = False,
               dedup_seed: int = 0,
               eps_scale: float = 1.0):
    """Estimated (u, z) of GENERATED samples, covariate-matched to the real ones.

    Per batch, generate as many samples as the matched real selection and assign
    them the SAME batch as those real samples, then run the encoder on the
    *generated* counts → estimated (u, z). Because the covariate matches real, the
    real↔generated overlay isolates generation fidelity in latent space (not a
    covariate shift). ``mode`` is 'vamp' (seed u by encoding real samples) or
    'prior' (u ~ N(0, I)).

    ``eps_scale`` is applied to the ENCODING of the generated counts, exactly as
    in :func:`latent_real` — the same view transform on both clouds, so the
    real<->generated overlay stays comparable at every lambda.  It deliberately
    does NOT rescale the residual used to SYNTHESISE the counts: those come from
    the model's own batch effect, and rescaling that would change what is being
    generated rather than how it is viewed.
    """
    import torch
    model, mt = _model(run, ref_run)
    if not latent_supported(mt):
        raise ValueError(f"model_type {mt!r} has no u/z latent")
    _, bundle = _bundle(ref_run)
    counts_all, b_all = bundle["dataset"].counts, bundle["b_n"]
    b_np = b_all.numpy()
    rows = _selected_rows(bundle, batch_ids, cap, seed, filter_col, filter_vals,
                          filter_dis, richness_range, batch_filters,
                          batch_filters_combine, batch_min_n,
                          one_per_subject, dedup_seed)
    u_blocks, z_blocks, sel = [], [], []
    with torch.no_grad():
        for bid in batch_ids:
            rb = rows[b_np[rows] == bid]
            n = len(rb)
            if n == 0:
                continue
            _, gc = model.generate(int(bid), n, mode=mode, vamp_counts=counts_all,
                                   vamp_s=b_all, return_counts=True)
            u_g, z_g = _encode_uz(model, gc.cpu().numpy(), np.full(n, int(bid)),
                                  eps_scale)
            u_blocks.append(u_g); z_blocks.append(z_g); sel.append(rb)
    if not u_blocks:
        L = int(model.latent_dim)
        return np.zeros((0, L)), np.zeros((0, L)), bundle["metadata"].iloc[[]].copy()
    md = bundle["metadata"].reset_index(drop=True).iloc[np.concatenate(sel)].reset_index(drop=True)
    return np.vstack(u_blocks), np.vstack(z_blocks), md


@st.cache_data(show_spinner=False)
def real_clr_pooled(ref_run: str, batch_ids: tuple[int, ...], cap: int, seed: int = 0,
                    filter_col: str = "(none)", filter_vals: tuple = (),
                    filter_dis: tuple = (), richness_range: tuple | None = None,
                    batch_filters: tuple = (), batch_filters_combine: str = "AND",
                    batch_min_n: int = 0, one_per_subject: bool = False,
                    dedup_seed: int = 0):
    """CLR of the OBSERVED real compositions for the SAME ``_selected_rows`` as
    :func:`latent_real` (identical batch_ids/cap/seed/filters → identical rows),
    so it aligns row-for-row with that call's ``(u, z, md)``. Used as a reference
    in the classifier test and PCA tabs: predicting a covariate from the raw data
    shows how much natural signal is in the composition itself. It is a fair
    reference for **u** (which should score at chance for batch — the batch has
    been removed) and a floor for **z**, whose covariate residual is keyed
    directly on the true batch id and so routinely scores above it. That reflects
    the model's per-batch bookkeeping, not extra signal recovered from the data.
    Returns (N, K) float array (empty if no rows)."""
    _, bundle = _bundle(ref_run)
    rows = _selected_rows(bundle, batch_ids, cap, seed, filter_col, filter_vals,
                          filter_dis, richness_range, batch_filters,
                          batch_filters_combine, batch_min_n,
                          one_per_subject, dedup_seed)
    if len(rows) == 0:
        return np.zeros((0, int(bundle["K"])))
    counts = bundle["dataset"].counts.numpy()[rows].astype(float)
    P = counts / np.clip(counts.sum(1, keepdims=True), 1.0, None)
    L = np.log(np.clip(P, 1e-6, None))
    return L - L.mean(1, keepdims=True)


@st.cache_data(show_spinner="Generating samples (observed/CLR)…")
def gen_clr_pooled(run: str, ref_run: str, batch_ids: tuple[int, ...], cap: int,
                   seed: int = 0, mode: str = "vamp", filter_col: str = "(none)",
                   filter_vals: tuple = (), filter_dis: tuple = (),
                   richness_range: tuple | None = None, batch_filters: tuple = (),
                   batch_filters_combine: str = "AND", batch_min_n: int = 0,
                   one_per_subject: bool = False, dedup_seed: int = 0):
    """CLR of GENERATED counts, covariate-matched to real — the observed-space
    (data, not latent) analog of :func:`latent_gen`: identical selection/
    generation loop, so the ``md`` returned alongside lines up with that
    function's own (they differ only in whether the sampled counts are encoded
    to z/v or CLR'd directly here) — lets the PCA tab show a real-vs-generated
    composition-space panel next to z/v using the same covariate-matched draw."""
    import torch
    model, mt = _model(run, ref_run)
    if not latent_supported(mt):
        raise ValueError(f"model_type {mt!r} has no z/v latent")
    _, bundle = _bundle(ref_run)
    counts_all, b_all = bundle["dataset"].counts, bundle["b_n"]
    b_np = b_all.numpy()
    rows = _selected_rows(bundle, batch_ids, cap, seed, filter_col, filter_vals,
                          filter_dis, richness_range, batch_filters,
                          batch_filters_combine, batch_min_n,
                          one_per_subject, dedup_seed)
    blocks, sel = [], []
    with torch.no_grad():
        for bid in batch_ids:
            rb = rows[b_np[rows] == bid]
            n = len(rb)
            if n == 0:
                continue
            _, gc = model.generate(int(bid), n, mode=mode, vamp_counts=counts_all,
                                   vamp_s=b_all, return_counts=True)
            blocks.append(gc.cpu().numpy()); sel.append(rb)
    if not blocks:
        return np.zeros((0, int(bundle["K"]))), bundle["metadata"].iloc[[]].copy()
    counts = np.concatenate(blocks).astype(float)
    P = counts / np.clip(counts.sum(1, keepdims=True), 1.0, None)
    L = np.log(np.clip(P, 1e-6, None))
    md = bundle["metadata"].reset_index(drop=True).iloc[np.concatenate(sel)].reset_index(drop=True)
    return L - L.mean(1, keepdims=True), md
