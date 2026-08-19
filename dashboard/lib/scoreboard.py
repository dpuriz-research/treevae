"""Flatten every scored run's metrics.json into one tidy table.

One row per scored run, one column per metric, so the Scoreboard page can filter
and sort it like a spreadsheet. Everything is read from disk; no model is loaded
and nothing is recomputed.

Each run is labelled with its experimental coordinates so the table can be
sliced by likelihood family or fitting method without the user knowing the
directory naming scheme. Likelihood and fitting method come from the
CHECKPOINT'S model_type, which is correct across every naming generation; only
the config set and free-form variant are read off the name, and those degrade
to blanks rather than guessing. A run is never dropped for failing to parse.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from .paths import OUTPUTS_DIR

#: metric columns promoted to the front of the table, in this order, when present
HEADLINE = [
    "rdr_hellinger2_equal_batch", "mmd2_equal_batch",
    "gen_richness_ratio", "gen_eff_rank_ratio",
]

#: friendlier column titles for the ones people actually sort on
PRETTY = {
    "rdr_hellinger2_equal_batch": "distance (h²)",
    "mmd2_equal_batch": "kernel (MMD²)",
    "rdr_hellinger2_pooled": "distance (pooled)",
    "mmd2_pooled": "kernel (pooled)",
    "gen_richness_ratio": "richness gen/real",
    "gen_eff_rank_ratio": "eff-rank gen/real",
    "n_batches_scored": "batches",
    "n_real_scored": "n real",
    "n_gen_scored": "n gen",
}

#: model_type -> (likelihood family, fitting method). This is the AUTHORITATIVE
#: source: it comes from the checkpoint, not from the directory name, so it is
#: correct for every naming generation. Parsing names alone was wrong on older
#: runs -- in "combined4_dm_iid_elbo" the leading token is the likelihood, but in
#: "combined4_uni_vae_dm_ref" the same position is the config set, so a
#: positional parse silently mislabels one or the other.
_MODEL_MAP = {
    "tree":       ("ltn", "neural"),
    "flat":       ("ln", "neural"),
    "dm_tree":    ("dtm", "neural"),
    "dm_flat":    ("dm", "neural"),
    "ltn_pg":     ("ltn", "exact"),
    "ln_pg":      ("ln", "exact"),
    "dtm_gibbs":  ("dtm", "exact"),
    "dm_gibbs":   ("dm", "exact"),
    "ltn_paper":  ("ltn", "direct"),
    "ln_paper":   ("ln", "direct"),
    "dtm_paper":  ("dtm", "direct"),
    "dm_paper":   ("dm", "direct"),
    "ltn_mn":     ("ltn-mn", "neural"),
    "mbgan":      ("mb-gan", "adversarial"),
    "cfm":        ("cfm", "flow"),
    "dtmm":       ("dtmm", "clustering"),
}

_KNOWN_SETS = {"uni", "zoo", "gold", "best", "arch", "niid", "ops", "depth",
               "ltnreg", "covrank", "goldstd", "xattnvar", "cfm", "age12"}


def _coords(cohort: str, run: str, model_type: str | None) -> dict:
    """Experimental coordinates for a run.

    Likelihood and fitting method come from the checkpoint's model_type; only
    the config SET and the free-form VARIANT are read off the name, and both
    degrade to blanks rather than guessing.
    """
    lik, inf = _MODEL_MAP.get(model_type or "", ("", ""))
    out = dict(set="", inference=inf, likelihood=lik, variant="")
    stem = run[len(cohort) + 1:] if run.startswith(cohort + "_") else run
    parts = [p for p in stem.split("_") if p]
    if not parts:
        return out
    if parts[0] in _KNOWN_SETS:
        out["set"] = parts[0]
        parts = parts[1:]
    # the variant is whatever follows the likelihood token, if it appears
    base = (model_type or "").split("_")[0]
    for i, p in enumerate(parts):
        if p in {lik, base, "vae", "paper", "gibbs"}:
            continue
        out["variant"] = "_".join(parts[i:])
        break
    return out


@st.cache_data(show_spinner="Reading scored runs…", ttl=30)
def load_scoreboard(_outputs: str = str(OUTPUTS_DIR)) -> pd.DataFrame:
    """One row per metrics.json under outputs/."""
    root = Path(_outputs)
    if not root.exists():
        return pd.DataFrame()
    rows = []
    for mp in sorted(root.rglob("metrics.json")):
        try:
            m = json.loads(mp.read_text())
        except Exception:  # noqa: BLE001 - a truncated file must not kill the page
            continue
        d = mp.parent
        rel = d.relative_to(root)
        cohort = rel.parts[1] if len(rel.parts) > 1 else (rel.parts[0] if rel.parts else "")
        run = d.name
        mt = m.get("model_type")
        rec = dict(cohort=cohort, run=run, **_coords(cohort, run, mt))
        rec["scored_at"] = pd.to_datetime(mp.stat().st_mtime, unit="s")
        rec["gen_mode"] = m.get("gen_mode")
        rec["model"] = mt

        # per-batch diversity, summarised to two ratios (1.00 = calibrated)
        pb = d / "metrics_per_batch.csv"
        if pb.exists():
            try:
                t = pd.read_csv(pb)
                for col, name in (("richness", "gen_richness_ratio"),
                                  ("eff_rank", "gen_eff_rank_ratio")):
                    rc, gc = f"real_{col}", f"gen_{col}"
                    if rc in t.columns and gc in t.columns:
                        r = (t[gc] / t[rc]).replace([float("inf"), -float("inf")], pd.NA)
                        rec[name] = float(r.median()) if r.notna().any() else None
            except Exception:  # noqa: BLE001
                pass

        for k, v in m.items():
            if isinstance(v, (int, float, str, bool)) or v is None:
                rec.setdefault(k, v)
        rows.append(rec)

    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)

    # drop columns that carry no information or are pure bookkeeping
    drop = {"logfile", "run_dir", "score_params", "rdr_max_hellinger2"}
    df = df[[c for c in df.columns if c not in drop]]

    lead = ["cohort", "run", "set", "inference", "likelihood", "variant",
            "model", "gen_mode", "scored_at"]
    mid = [c for c in HEADLINE if c in df.columns]
    tail = sorted(c for c in df.columns if c not in lead + mid)
    return df[[c for c in lead + mid + tail if c in df.columns]]


def weighting_columns(df: pd.DataFrame) -> dict[str, list[str]]:
    """Group the per-scheme aggregate columns by metric, for the compare view."""
    out: dict[str, list[str]] = {}
    for c in df.columns:
        if "_w_" in c:
            out.setdefault(c.split("_w_")[0], []).append(c)
    return {k: sorted(v) for k, v in out.items() if len(v) > 1}
