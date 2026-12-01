#!/usr/bin/env python
"""Covariance-shape x eps-routing sweep, under the dirichlet default (2026-09-02).

Sweeps, on ``model="tree"``/``model="flat"`` directly:
  * ``psi_cov``/``logit_cov``: {diag, lowrank, full, glasso x {lambda=1,10,100}}
  * ``psi_eps_to_mlp``/``logit_eps_to_mlp``: {False, True} -- does the Beta-Binomial/
    Dirichlet concentration head see z alone, or [z, eps] concatenated?
  * ``loss_mode``: {elbo, elbo_mrvi}
on the same three cmd cohorts as the active GOLD/best matrix (combined4,
disease_nonnewborn, healthy_nonnewborn). 3 x 2 x 6 x 2 x 2 = 144 cells.

zero_inflated (fixed 2026-09-04)
--------------------------------
Every cell trains gate-FREE. The GOLD bases this sweep copies from used to say
``zero_inflated: true`` (inherited from before the dirichlet default existed);
that has been corrected in the GOLD/best JSON files themselves, for the same
reason dm_tree/dm_flat's GOLD cells already do this -- once the decoder's own
Beta-Binomial/Dirichlet draw supplies dispersion, an external gate on top
double-suppresses. Measured on the FIRST (gate-still-on) covshape run
2026-09-03: combined4 LTN generated richness 17.5-23.7 against real 57.3
(30-41%), LN 33-35 (58-61%) -- h2 sat at 0.19-0.24 for LTN, near the 0.293
disjoint-supports ceiling. This sweep is the corrected rerun.

NOT the old sweep_psicov
-------------------------
``configs/treevae/sweep_psicov`` already swept diag/glasso, but on
``model="ltn_cov"`` (``LTNCovVAE``) -- a SEPARATE class whose own ``psi_cov``
covariance is added DIRECTLY to psi (permanently the old "legacy" semantics,
gate-free by construction, no psi_dist/eps_to_mlp axis at all). This sweep
varies psi_cov/logit_cov (and now eps_to_mlp) as constructor inputs on
TreeRatioVAE/FlatVAE directly -- the classes the active GOLD/best matrix
actually trains -- where psi_cov governs eps's own upstream posterior/prior,
which FEEDS the Beta-Binomial/Dirichlet concentration head, not an additive
residual on psi/logits directly.

Base configs
------------
Each cell is the matching cohort+family+loss_mode GOLD cell
(configs/treevae/gold/<cohort>_{ltn,ln}_iid_elbo[_mrvi].json), with ONLY
psi_cov/logit_cov (+glasso_lambda), psi_eps_to_mlp/logit_eps_to_mlp, and
zero_inflated=false overlaid -- so any difference between arms on the same
loss_mode is attributable to the covariance shape and eps-routing axes alone.
psi_dist/logit_dist themselves stay silent (inherit loader.py's "dirichlet"
default).

Usage
-----
    python experiments/build_covshape_sweep.py --write
    python experiments/build_covshape_sweep.py --validate
    python experiments/build_covshape_sweep.py --list
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CATALOG = ROOT / "configs" / "treevae" / "sweep_covshape"
GOLD = ROOT / "configs" / "treevae" / "gold"

COHORTS = ("combined4", "disease_nonnewborn", "healthy_nonnewborn")
LOSS_MODES = ("elbo", "elbo_mrvi")
EPS_TO_MLP = (False, True)

#: family -> (GOLD model tag in filenames, the cov-shape config key,
#:            the eps-routing config key)
FAMILIES = {
    "ltn": ("tree", "psi_cov", "psi_eps_to_mlp"),
    "ln":  ("flat", "logit_cov", "logit_eps_to_mlp"),
}

#: cov-shape arms. glasso's "different weights" are lambda in {1, 10, 100},
#: matching this project's own established psicov sweep precedent exactly.
GLASSO_LAMBDAS = (1.0, 10.0, 100.0)


def cov_arms(cov_key: str):
    """(slug, {cov_key: mode, [glasso_lambda: lam]}) for one family's cov key."""
    arms = [(mode, {cov_key: mode}) for mode in ("diag", "lowrank", "full")]
    for lam in GLASSO_LAMBDAS:
        arms.append((f"glasso_lam{int(lam)}", {cov_key: "glasso", "glasso_lambda": lam}))
    return arms


def build_entries() -> list[tuple[str, dict]]:
    out: list[tuple[str, dict]] = []
    seen: set[str] = set()
    for cohort in COHORTS:
        for fam_tag, (model, cov_key, eps_key) in FAMILIES.items():
            for loss_mode in LOSS_MODES:
                suffix = "" if loss_mode == "elbo" else "_mrvi"
                base_path = GOLD / f"{cohort}_{fam_tag}_iid_elbo{suffix}.json"
                if not base_path.exists():
                    raise FileNotFoundError(f"missing GOLD base: {base_path}")
                base = json.loads(base_path.read_text())
                assert base["model"] == model, (base_path, base["model"], model)
                assert base["zero_inflated"] is False, (
                    f"{base_path}: expected the corrected zero_inflated=false GOLD "
                    "base (see module docstring) -- got True. Fix the GOLD config "
                    "first, not this sweep.")
                for cov_name, cov_val in cov_arms(cov_key):
                    for eps_to_mlp in EPS_TO_MLP:
                        cfg = copy.deepcopy(base)
                        cfg.update(cov_val)
                        cfg[eps_key] = eps_to_mlp
                        eps_tag = "zeps" if eps_to_mlp else "zonly"
                        slug = f"{cohort}_covshape_{fam_tag}_{cov_name}_{eps_tag}_{loss_mode}"
                        if slug in seen:
                            raise RuntimeError(f"duplicate cell {slug}")
                        seen.add(slug)
                        cfg["out_dir"] = f"outputs/gold/covshape/{slug}"
                        cfg["_comment"] = (
                            f"Covariance-shape x eps-routing sweep, model={model} "
                            f"{cov_key}={cov_val.get(cov_key)}"
                            + (f" glasso_lambda={cov_val['glasso_lambda']}" if "glasso_lambda" in cov_val else "")
                            + f" {eps_key}={eps_to_mlp}, loss_mode={loss_mode}, "
                            f"zero_inflated=False. Base = GOLD cell {base_path.name}, "
                            f"only {cov_key}"
                            + ("/glasso_lambda" if "glasso_lambda" in cov_val else "")
                            + f"/{eps_key} overlaid. psi_dist/logit_dist left silent -- "
                            "inherits loader.py's current default ('dirichlet'). See "
                            "module docstring: this is NOT the old ltn_cov/ln_cov "
                            "sweep_psicov; it varies the SAME axis as an input to "
                            "TreeRatioVAE/FlatVAE directly."
                        )
                        out.append((slug, cfg))
    return out


def _validate_one(slug: str, cfg: dict, base_dir: Path) -> None:
    fam_tag = "ltn" if cfg["model"] == "tree" else "ln"
    cov_key = "psi_cov" if cfg["model"] == "tree" else "logit_cov"
    eps_key = "psi_eps_to_mlp" if cfg["model"] == "tree" else "logit_eps_to_mlp"
    assert cfg["model"] in ("tree", "flat"), f"{slug}: unexpected model {cfg['model']}"
    assert cfg[cov_key] in ("diag", "lowrank", "full", "glasso"), slug
    if cfg[cov_key] == "glasso":
        assert cfg.get("glasso_lambda") in GLASSO_LAMBDAS, slug
    else:
        assert "glasso_lambda" not in cfg, f"{slug}: glasso_lambda set without psi_cov=glasso"
    assert cfg[eps_key] in (False, True), f"{slug}: {eps_key} must be explicit True/False"
    assert cfg["loss_mode"] in LOSS_MODES, slug
    assert cfg["zero_inflated"] is False, f"{slug}: this sweep trains gate-free (see docstring)"
    for key in ("psi_dist", "logit_dist", "psi_explicit_effects",
                "logit_explicit_effects", "psi_cov_effect"):
        assert key not in cfg, f"{slug}: {key} should stay silent (inherit loader default)"
    assert cfg["count_depth"] == "n_reads", slug
    assert "outputs/gold/covshape/" in cfg["out_dir"], slug


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--catalog", type=Path, default=CATALOG)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    entries = build_entries()

    if args.list or not (args.write or args.validate):
        print(f"{len(entries)} cells = {len(COHORTS)} cohorts x {len(FAMILIES)} families x "
              f"{len(cov_arms('psi_cov'))} cov arms x {len(EPS_TO_MLP)} eps-routing x "
              f"{len(LOSS_MODES)} loss modes")
        for slug, cfg in entries:
            cov_key = "psi_cov" if cfg["model"] == "tree" else "logit_cov"
            eps_key = "psi_eps_to_mlp" if cfg["model"] == "tree" else "logit_eps_to_mlp"
            print(f"  {slug:58s} model={cfg['model']:5s} {cov_key}={cfg[cov_key]:8s} "
                  f"lam={cfg.get('glasso_lambda','-'):<6} {eps_key}={cfg[eps_key]!s:5s} "
                  f"loss={cfg['loss_mode']}")
        return

    if args.write:
        args.catalog.mkdir(parents=True, exist_ok=True)
        for slug, cfg in entries:
            _validate_one(slug, cfg, args.catalog)
            (args.catalog / f"{slug}.json").write_text(json.dumps(cfg, indent=2) + "\n")
        print(f"wrote {len(entries)} configs to {args.catalog}")

    if args.validate:
        on_disk = sorted(p.stem for p in args.catalog.glob("*.json"))
        expected = sorted(slug for slug, _ in entries)
        assert on_disk == expected, f"catalog mismatch\n  diff: {set(on_disk) ^ set(expected)}"
        for slug, _cfg in entries:
            _validate_one(slug, json.loads((args.catalog / f"{slug}.json").read_text()), args.catalog)
        print(f"validated {len(entries)} configs in {args.catalog}")


if __name__ == "__main__":
    main()
