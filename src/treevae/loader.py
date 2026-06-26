"""
treevae/loader.py — dispatch a config to the right data+tree builder.

A config selects its data source with the optional ``"loader"`` key:
  "cmd"  (default) — curatedMetagenomicData via ``data.build_dataset``
  "hmc"            — Human Microbiome Compendium via ``hmc.build_hmc_dataset``

Both builders return the identical bundle dict, so every experiment script can
call ``load_bundle(cfg, root)`` and stay source-agnostic.
"""

from pathlib import Path

from .data import build_dataset
from .hmc import build_hmc_dataset
from .model import TreeRatioVAE, FlatVAE
from .dm import TreeDMVAE, FlatDMVAE
from .mbgan import MBGAN


def load_bundle(cfg: dict, root: Path) -> dict:
    """Build the data+tree bundle for ``cfg`` (dispatched on cfg['loader'])."""
    loader = cfg.get("loader", "cmd")
    if loader == "cmd":
        return build_dataset(
            data_dir        = root / cfg["data_dir"],
            tree_path       = root / cfg["tree_path"],
            min_prevalence  = cfg["min_prevalence"],
            body_site       = cfg["body_site"],
            count_depth     = cfg["count_depth"],
            seed            = cfg["seed"],
            exclude_studies = cfg.get("exclude_studies"),
            include_studies = cfg.get("include_studies"),
            min_study_participants = cfg.get("min_study_participants", 0),
            batch_col       = cfg.get("batch_col", "study_name"),
            label_col       = cfg.get("label_col", "disease"),
        )
    if loader == "hmc":
        tree_mode = cfg.get("tree_mode", "metaphlan")
        tree_path = (root / cfg["tree_path"]) if cfg.get("tree_path") else None
        return build_hmc_dataset(
            data_dir        = root / cfg["data_dir"],
            min_prevalence  = cfg["min_prevalence"],
            sample_type     = cfg.get("sample_type", "stool"),
            count_depth     = cfg["count_depth"],
            seed            = cfg["seed"],
            exclude_studies = cfg.get("exclude_studies"),
            regions         = cfg.get("regions"),
            min_study_samples = cfg.get("min_study_samples", 0),
            max_samples     = cfg.get("max_samples"),
            tree_mode       = tree_mode,
            tree_path       = tree_path,
            batch_col       = cfg.get("batch_col", "project"),
        )
    raise ValueError(f"unknown loader {loader!r} (expected 'cmd' or 'hmc')")


def build_model(ckpt: dict, bundle: dict, device=None):
    """Reconstruct a generator from a saved checkpoint + its data bundle.

    Dispatches on ckpt['model_type'] ('tree' | 'flat' | 'mbgan'; default 'tree'
    for back-compat) and loads the saved weights.  All three expose the same
    ``generate(batch_id, n, mode=..., vamp_counts=..., vamp_b=..., return_counts=
    True)`` interface, so the evaluation scripts are model-agnostic.
    """
    cfg   = ckpt["config"]
    mtype = ckpt.get("model_type", "tree")
    n_labels = ckpt.get("n_labels", bundle.get("n_labels", 1))
    uz_type  = ckpt.get("uz_type", cfg.get("uz_type", "film"))
    # encoder conditioning: "batch" (legacy default → pre-existing checkpoints) |
    # "label" (MrVI-faithful: FiLM on s_n, never b_n). Only TreeRatioVAE/FlatVAE
    # accept it; the DM siblings (dm_tree/dm_flat) keep the legacy encoder.
    enc_cond = ckpt.get("enc_cond", cfg.get("enc_cond", "batch"))
    # FIXED by default (mrvi learn_z_u_prior_scale=False); see model.uz_z_and_penalty.
    uz_kwargs = dict(zu_prior_scale=cfg.get("zu_prior_scale", 0.0),
                      learn_zu_prior_scale=cfg.get("learn_zu_prior_scale", False),
                      kl_z_weight=cfg.get("kl_z_weight", 1.0))
    common = dict(K=bundle["K"], n_batches=bundle["n_batches"],
                  count_depth=cfg["count_depth"], n_labels=n_labels)
    tree_cls = {"tree": TreeRatioVAE, "dm_tree": TreeDMVAE}
    flat_cls = {"flat": FlatVAE, "dm_flat": FlatDMVAE}
    if mtype in tree_cls:
        model = tree_cls[mtype](
            n_nodes=bundle["n_nodes"], left_mask=bundle["left_mask"],
            parent_mask=bundle["parent_mask"], latent_dim=cfg["latent_dim"],
            hidden=cfg["hidden"], n_layers=cfg["n_layers"],
            batch_mode=cfg.get("batch_mode", "fixed"), re_dim=cfg.get("re_dim", 16),
            uz_type=uz_type,
            psi_explicit_effects=cfg.get("psi_explicit_effects", False),
            psi_noise_rank=cfg.get("psi_noise_rank", 8),
            **({"enc_cond": enc_cond} if mtype == "tree" else {}),
            **uz_kwargs, **common)
    elif mtype in flat_cls:
        model = flat_cls[mtype](
            latent_dim=cfg["latent_dim"], hidden=cfg["hidden"],
            n_layers=cfg["n_layers"], batch_mode=cfg.get("batch_mode", "fixed"),
            re_dim=cfg.get("re_dim", 16), uz_type=uz_type,
            **({"enc_cond": enc_cond} if mtype == "flat" else {}),
            **uz_kwargs, **common)
    elif mtype == "mbgan":
        # MB-GAN is label-agnostic (no s_n / u->z), so it does NOT take n_labels.
        model = MBGAN(
            noise_dim=cfg.get("noise_dim", 32), emb_dim=cfg.get("emb_dim", 16),
            hidden=cfg["hidden"], n_layers=cfg["n_layers"],
            gp_lambda=cfg.get("gp_lambda", 10.0), n_critic=cfg.get("n_critic", 5),
            K=bundle["K"], n_batches=bundle["n_batches"],
            count_depth=cfg["count_depth"])
    else:
        raise ValueError(f"unknown model_type {mtype!r}")
    # strict=False keeps pre-MrVI-penalty checkpoints (no pz_scale) loadable;
    # pz_scale only affects the ELBO, never generation/eval, so the default is safe.
    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
    extra = [k for k in (list(missing) + list(unexpected)) if k != "pz_scale"]
    if extra:
        raise RuntimeError(f"checkpoint mismatch beyond pz_scale: "
                           f"missing={list(missing)} unexpected={list(unexpected)}")
    if device is not None:
        model = model.to(device)
    model.eval()
    return model
