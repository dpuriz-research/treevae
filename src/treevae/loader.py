"""
treevae/loader.py — dispatch a config to the right data+tree builder, and
reconstruct a fitted model from a checkpoint.

A config selects its data source with the optional ``"loader"`` key:
  "cmd"  (default) — curatedMetagenomicData via ``data.build_dataset``
  "hmc"            — Human Microbiome Compendium via ``hmc.build_hmc_dataset``

Both builders return the identical bundle dict, so every experiment script can
call ``load_bundle(cfg, root)`` and stay source-agnostic.

THE MODELLED COVARIATE IS THE BATCH.  ``bundle["s_n"]`` still carries the
phenotype codes from ``label_col`` (disease / age_category / …) because the
dashboard scores and colours by them, but no model conditions on it.  Use
``covariate(cfg, bundle)`` to get the tensor every model's ``elbo``/``generate``
should be driven by — it returns the batch codes, or a constant-zero vector under
``unconditional_sn``.
"""

import json
from pathlib import Path

import torch

from .data import build_dataset
from .hmc import build_hmc_dataset
from .model import TreeRatioVAE, FlatVAE, LOSS_MODES
from .dm import TreeDMVAE, FlatDMVAE
from .mbgan import MBGAN
from .ltn_cov import LTNCovVAE, LNCovVAE
from .pln import PLNVAE, PLNTreeVAE

#: model types whose decoder is stochastic ONLY through the psi residual, so
#: that residual is what makes p(psi | z) a distribution rather than a point.
#: Everything else in TREE_CLS draws its own per-sample noise (dm_tree's Beta,
#: ltn_cov's node covariance) and must not stack a second one on top.
PSI_RESIDUAL_IS_THE_NOISE = frozenset({"tree"})

#: model_type -> class, for the VAE-family constructors that share `common`
TREE_CLS = {"tree": TreeRatioVAE, "dm_tree": TreeDMVAE,
            "ltn_cov": LTNCovVAE, "pln_tree": PLNTreeVAE}
FLAT_CLS = {"flat": FlatVAE, "dm_flat": FlatDMVAE, "ln_cov": LNCovVAE,
            "pln": PLNVAE}

#: The PLN family MODELS the sequencing depth rather than conditioning on it,
#: and does so as the papers define it: PLN's K taxon log-rates are jointly
#: Gaussian, PLN-Tree's latent is a Markov chain down the tree levels (pln.py).
#: They take neither the psi_*/logit_* residual block nor the gate; they do take
#: an init for the log-rate, which is why they are named here.
PLN_MODELS = frozenset({"pln", "pln_tree"})

#: "LN/LTN with a Poisson start" -- the SAME composition model with a
#: log-normal Poisson head for the total bolted on (``model._init_common``'s
#: ``poisson_depth``).  This is what ``pln``/``pln_tree`` meant before
#: 2026-09-08; it is now an ablation flag on the LN/LTN classes themselves, so
#: "is N modelled?" can be read as one factor against those models rather than
#: as a separate family.  ``build_model`` re-routes pre-2026-09-08 pln
#: checkpoints here -- see ``_legacy_poisson_root``.
POISSON_DEPTH_MODELS = frozenset({"tree", "flat"})


def load_bundle(cfg: dict, root: Path) -> dict:
    """Build the data+tree bundle for ``cfg`` (dispatched on cfg['loader'])."""
    loader = cfg.get("loader", "cmd")
    if loader == "cmd":
        return build_dataset(
            data_dir        = root / cfg["data_dir"],
            tree_path       = root / cfg["tree_path"],
            min_prevalence  = cfg["min_prevalence"],
            top_n           = cfg.get("top_n"),
            rand_n          = cfg.get("rand_n", 0),
            body_site       = cfg["body_site"],
            count_depth     = cfg["count_depth"],
            min_real_depth  = cfg.get("min_real_depth", 10_000),
            rarefy_frac     = cfg.get("rarefy_frac", 1.0),
            min_rarefied_depth = cfg.get("min_rarefied_depth", 10),
            rarefy_soft_floor = cfg.get("rarefy_soft_floor"),
            rarefy_soft_power = cfg.get("rarefy_soft_power", 4.0),
            min_richness    = cfg.get("min_richness", 0),
            seed            = cfg["seed"],
            exclude_studies = cfg.get("exclude_studies"),
            include_studies = cfg.get("include_studies"),
            min_study_participants = cfg.get("min_study_participants", 0),
            min_study_samples      = cfg.get("min_study_samples", 0),
            batch_col       = cfg.get("batch_col", "study_name"),
            label_col       = cfg.get("label_col", "disease"),
            batch_presence_filters = cfg.get("batch_presence_filters"),
            batch_presence_combine = cfg.get("batch_presence_combine", "AND"),
            batch_presence_min_n   = cfg.get("batch_presence_min_n", 0),
            batch_presence_min_n_scope = cfg.get("batch_presence_min_n_scope", "all"),
            batch_presence_order   = cfg.get("batch_presence_order", "after_prevalence"),
            row_filter_col      = cfg.get("row_filter_col"),
            row_filter_vals     = cfg.get("row_filter_vals"),
            row_filter_diseases = cfg.get("row_filter_diseases"),
            one_per_subject     = cfg.get("one_per_subject", False),
            subject_col         = cfg.get("subject_col", "subject_id"),
            dedup_seed          = cfg.get("dedup_seed", 0),
            dedup_before_cohort_filter = cfg.get("dedup_before_cohort_filter", False),
            taxa_override = cfg.get("taxa_override"),
            include_samples = (json.loads((root / cfg["include_samples_file"]).read_text())
                               if cfg.get("include_samples_file") else None),
        )
    if loader == "hmc":
        if cfg.get("one_per_subject"):
            print("[hmc] one_per_subject requested but HMC has no per-sample subject "
                  "id — training on the full cohort.")
        tree_mode = cfg.get("tree_mode", "metaphlan")
        tree_path = (root / cfg["tree_path"]) if cfg.get("tree_path") else None
        return build_hmc_dataset(
            data_dir        = root / cfg["data_dir"],
            min_prevalence  = cfg["min_prevalence"],
            sample_type     = cfg.get("sample_type", "stool"),
            sample_type_exclude = cfg.get("sample_type_exclude"),
            min_depth       = cfg.get("min_depth", 0),
            min_richness    = cfg.get("min_richness", 0),
            count_depth     = cfg["count_depth"],
            rarefy_frac     = cfg.get("rarefy_frac", 1.0),
            min_rarefied_depth = cfg.get("min_rarefied_depth", 10),
            rarefy_soft_floor = cfg.get("rarefy_soft_floor"),
            rarefy_soft_power = cfg.get("rarefy_soft_power", 4.0),
            seed            = cfg["seed"],
            exclude_studies = cfg.get("exclude_studies"),
            regions         = cfg.get("regions"),
            min_study_samples = cfg.get("min_study_samples", 0),
            max_samples     = cfg.get("max_samples"),
            tree_mode       = tree_mode,
            tree_path       = tree_path,
            batch_col       = cfg.get("batch_col", "project"),
            exact_taxa_filter = cfg.get("exact_taxa_filter", True),
            exclude_fully_unclassified_taxa = cfg.get(
                "exclude_fully_unclassified_taxa", False),
            require_all_tree_taxa = cfg.get("require_all_tree_taxa", False),
        )
    raise ValueError(f"unknown loader {loader!r} (expected 'cmd' or 'hmc')")


#: EXACTLY the config keys ``load_bundle`` reads, per loader.  Kept next to it
#: so the two cannot drift.  Any script that scores many runs of one cohort
#: should cache bundles on ``bundle_signature(cfg)`` rather than on the whole
#: config: two runs that differ only in ``model``/``uz_type``/``psi_cov`` share
#: a bundle exactly, and rebuilding it per run is the difference between one
#: two-pass scan of HMC's 168k x 4,680 table and one per scored run.
BUNDLE_KEYS = {
    "cmd": ("data_dir", "tree_path", "min_prevalence", "top_n", "rand_n",
            "body_site", "count_depth", "min_real_depth", "min_richness", "seed",
            "rarefy_frac", "min_rarefied_depth", "rarefy_soft_floor", "rarefy_soft_power",
            "exclude_studies", "include_studies", "min_study_participants",
            "min_study_samples", "batch_col", "label_col",
            "batch_presence_filters", "batch_presence_combine",
            "batch_presence_min_n", "batch_presence_min_n_scope",
            "batch_presence_order", "row_filter_col", "row_filter_vals",
            "row_filter_diseases", "one_per_subject", "subject_col",
            "dedup_seed", "dedup_before_cohort_filter", "taxa_override",
            "include_samples_file"),
    "hmc": ("data_dir", "min_prevalence", "sample_type", "sample_type_exclude",
            "min_depth", "min_richness", "count_depth", "seed",
            "rarefy_frac", "min_rarefied_depth", "rarefy_soft_floor", "rarefy_soft_power",
            "exclude_studies", "regions", "min_study_samples", "max_samples",
            "tree_mode", "tree_path", "batch_col", "exact_taxa_filter",
            "exclude_fully_unclassified_taxa", "require_all_tree_taxa",
            "one_per_subject"),
}


def bundle_signature(cfg: dict) -> str:
    """A hashable key identifying the BUNDLE ``cfg`` would build.

    Deliberately ignores every model/optimisation key, so a sweep over models on
    one cohort loads its data once.  Uses ``repr`` of the sorted (key, value)
    pairs so list-valued filters (include_studies, row_filter_vals, ...)
    participate; a key the config omits is recorded as absent, matching
    ``load_bundle``'s own ``cfg.get`` defaults.
    """
    loader = cfg.get("loader", "cmd")
    keys = BUNDLE_KEYS.get(loader)
    if keys is None:
        raise ValueError(f"unknown loader {loader!r} (expected 'cmd' or 'hmc')")
    return repr((loader, [(k, cfg[k]) for k in keys if k in cfg]))


def is_unconditional(cfg: dict) -> bool:
    """True when the config asks for no covariate conditioning at all.

    Also true automatically on a single-study cohort, where the batch covariate
    is degenerate (one level) and every conditioning module would be a no-op.
    """
    return bool(cfg.get("unconditional_sn", False))


def covariate(bundle: dict) -> torch.Tensor:
    """The per-sample covariate index every model is driven by = the batch codes.

    Always the REAL batch index, even under ``unconditional_sn``: a model built
    unconditional has no u→z module and a level-1 encoder/gate, so it ignores the
    index for everything learned — but the data-derived zero-inflation modes
    (``zi_mode`` batch_wide / batch_binom) still need the true batch to look up
    their structural-absence tables.
    """
    return bundle["b_n"]


def common_kwargs(cfg: dict, bundle: dict, n_subjects=None) -> dict:
    """Constructor kwargs shared by every VAE-family model."""
    loss_mode = cfg.get("loss_mode", "elbo")
    if loss_mode not in LOSS_MODES:
        raise ValueError(f"loss_mode={loss_mode!r} not in {LOSS_MODES}")
    return dict(
        K=bundle["K"], n_batches=bundle["n_batches"],
        latent_dim=cfg["latent_dim"], hidden=cfg["hidden"],
        n_layers=cfg["n_layers"], count_depth=cfg["count_depth"],
        unconditional=is_unconditional(cfg) or int(bundle["n_batches"]) <= 1,
        uz_type=cfg.get("uz_type", "xattn1"),
        uz_kwargs=cfg.get("uz_kwargs"),
        # Matched conditional latent random effect.  The defaults make legacy
        # checkpoints/state dicts parameter-identical, while one config switch
        # enables the same p(r|u,b)/q(r|x,u,b) mode for LTN, DTM and LN.
        latent_batch_re_mode=cfg.get("latent_batch_re_mode", "none"),
        latent_batch_re_hidden=cfg.get("latent_batch_re_hidden", 64),
        latent_batch_re_layers=cfg.get("latent_batch_re_layers", 1),
        latent_batch_re_embed_dim=cfg.get("latent_batch_re_embed_dim", 16),
        latent_batch_re_conditioner=cfg.get("latent_batch_re_conditioner", "mlp"),
        latent_batch_re_init_logvar=cfg.get("latent_batch_re_init_logvar", -4.0),
        enc_cond=cfg.get("enc_cond", "cov"),
        # Fitted prior on u. UNIVERSAL as of 2026-09-12: this used to be
        # forwarded only for model_type=="tree", so a config naming a
        # learned/MoG prior on LN, DM, DTM or the PLN family had the key
        # silently dropped and trained a plain N(0,I) run under a name claiming
        # otherwise. Section 3.3.3 compares priors across likelihoods, so it has
        # to reach all of them. "vamp" is handled in build_vae (it wraps the
        # class rather than being a constructor argument). The Gaussian
        # VampPrior wraps a standard Gaussian latent; ``vamp_dirichlet`` wraps
        # a Dirichlet latent and replaces Dir(1,...,1) with a mixture of
        # Dirichlet pseudo-posteriors.
        u_prior=("standard" if cfg.get("u_prior", "standard") == "vamp"
                 else "dirichlet" if cfg.get("u_prior") == "vamp_dirichlet"
                 else cfg.get("u_prior", "standard")),
        u_prior_components=cfg.get("u_prior_components", 8),
        u_prior_min_logvar=cfg.get("u_prior_min_logvar", -8.0),
        loss_mode=loss_mode,
        kl_z_weight=cfg.get("kl_z_weight", 1.0),
        zu_prior_scale=cfg.get("zu_prior_scale", 0.0),
        learn_zu_prior_scale=cfg.get("learn_zu_prior_scale", False),
        sn_head_weight=cfg.get("sn_head_weight", 0.0),
        # ABACO-style adversarial batch-invariance penalty on u -- see
        # model.u_adv_loss. Off by default (weight=0), applies to every VAE
        # family uniformly (u/s_n are shared across all of them), unlike
        # psi_dist/logit_dist which are per-likelihood-family.
        u_adv_weight=cfg.get("u_adv_weight", 0.0),
        u_adv_hidden=cfg.get("u_adv_hidden", 64),
        u_adv_n_layers=cfg.get("u_adv_n_layers", 1),
        u_adv_grl_lambda=cfg.get("u_adv_grl_lambda", 1.0),
        sample_mode=cfg.get("sample_mode", "iid"),
        n_subjects=(n_subjects if n_subjects is not None
                    else bundle.get("n_subjects", 0)),
        zero_inflated=cfg.get("zero_inflated", cfg.get("hurdle_gate", True)),
        zi_mode=cfg.get("zi_mode", "per_sample"),
        zi_gate_source=cfg.get("zi_gate_source", "batch"),
        zi_objective=cfg.get("zi_objective", "legacy_presence"),
        zi_max_states=cfg.get("zi_max_states", 65_536),
        batch_taxon_present=bundle.get("batch_taxon_present"),
        batch_taxon_prev=bundle.get("batch_taxon_prev"),
        batch_depth_pool=bundle.get("batch_depth_pool"),
        batch_depth_pool_n=bundle.get("batch_depth_pool_n"),
        # The generative model of the sequencing depth N (model.DEPTH_GEN_MODES).
        # "empirical" is the data-derived default and is what every existing
        # config gets by staying silent, so nothing already trained moves.
        depth_gen=cfg.get("depth_gen", "empirical"),
        # Covariance shape of q(u | x, s) (model.ENC_COV_MODES). "diag" is the
        # mean-field posterior everything so far was trained with, so a config
        # that stays silent is bit-identical.
        enc_cov=cfg.get("enc_cov", "diag"),
        enc_cov_rank=cfg.get("enc_cov_rank", 4),
    )


def _poisson_depth_extras(cfg: dict) -> dict:
    """The ``poisson_depth`` ablation kwarg for the LN/LTN classes.

    ``init_log_rate`` is NOT set here: it is read off the cohort's real depths
    and therefore needs the bundle, so ``build_vae`` adds it.
    """
    return {"poisson_depth": bool(cfg.get("poisson_depth", False))}


def _chain_cov(cfg: dict) -> str:
    """PLN-Tree's per-transition covariance shape.

    Accepts the catalogue's ``psi_cov`` key so the covariance axis reads the
    same for this family as for the others, but only the shapes a transition
    KERNEL can take: ``glasso`` is a shrinkage prior on one global precision
    matrix and has no per-transition meaning, so it is refused loudly rather
    than silently mapped onto ``full``.
    """
    from .pln import CHAIN_COV_MODES
    cov = cfg.get("chain_cov", cfg.get("psi_cov", "diag"))
    if cov not in CHAIN_COV_MODES:
        raise ValueError(
            f"pln_tree: chain covariance must be one of {CHAIN_COV_MODES}, got "
            f"{cov!r}. PLN-Tree's covariance is a per-LEVEL transition kernel "
            "decoded from the previous level, so a graphical-lasso prior on a "
            "single global precision matrix does not apply; use 'full' for an "
            "unpenalised layer covariance.")
    return cov


def model_extras(model_type: str, cfg: dict) -> dict:
    """Model-specific constructor kwargs (no __init__ here takes **kwargs)."""
    if model_type in ("dm_tree", "dm_flat"):
        # poisson_depth reaches the conjugate families too (added 2026-09-08).
        # TreeDMVAE/FlatDMVAE already call depth_loss(), which dispatches on the
        # presence of self.total, and their __init__ already accepted the kwarg
        # -- only THIS forwarding was missing, so a config setting
        # poisson_depth: true on dm_tree/dm_flat was accepted and SILENTLY
        # IGNORED, training a plain DM under a name claiming a Poisson root.
        # build_vae's init_log_rate gate keys off extras["poisson_depth"], so
        # the rate initialisation follows automatically.
        return {"free_bits": cfg.get("free_bits", 0.0),
                "gen_conc_floor": cfg.get("gen_conc_floor", 0.0),
                **_poisson_depth_extras(cfg)}
    if model_type == "pln_tree":
        # PLN-Tree (arXiv 2406.17361): a latent Markov chain down the tree
        # LEVELS. It shares no output-head kwargs with LTN -- there is no psi
        # residual, no psi_dist and no gate -- so it takes its own block.
        # ``psi_cov`` is accepted as the covariance key the rest of the
        # catalogue uses, mapped onto the chain's per-transition covariance.
        return {"chain_hidden": cfg.get("chain_hidden", 64),
                "chain_cov": _chain_cov(cfg),
                "chain_rank": cfg.get("chain_rank", 4),
                "chain_rnn_hidden": cfg.get("chain_rnn_hidden", 64),
                "free_bits": cfg.get("free_bits", 0.0)}
    if model_type == "pln":
        # Multivariate PLN: phi ~ N(mu(z), Sigma) over the K taxon log-rates.
        # ``phi_cov`` names Sigma and takes the whole diag/lowrank/full/glasso
        # family; ``logit_cov`` is accepted as an alias so a config written for
        # the flat catalogue keys still selects the covariance it names.
        return {"phi_cov": cfg.get("phi_cov", cfg.get("logit_cov", "lowrank")),
                "phi_noise_rank": cfg.get("phi_noise_rank",
                                          cfg.get("logit_noise_rank", 8)),
                "glasso_lambda": cfg.get("glasso_lambda", 10.0),
                "free_bits": cfg.get("free_bits", 0.0)}
    if model_type == "tree":
        # All extras are off-by-default, so a legacy "tree" config is
        # bit-identical. ``u_prior`` MOVED to common_kwargs on 2026-09-12 -- it
        # is shared scaffold (u exists in every family), and keeping it here
        # meant every non-tree config asking for a fitted prior silently got
        # N(0, I). ``psi_dist``/``psi_eps_to_mlp`` ARE genuinely "tree"-only: dm_tree and
        # ltn_cov each already have their own, DIFFERENT stochastic-output
        # mechanism (dm_tree's dec_ab Beta head, ltn_cov's separate psi_cov
        # module) and must never receive these -- see TreeRatioVAE's psi_dist
        # constructor docstring for what the values mean.
        return {"free_bits": cfg.get("free_bits", 0.0),
                "u_min_logvar": cfg.get("u_min_logvar", float("-inf")),
                # REVERTED to "legacy" on 2026-09-05. The 2026-09-02 flip to
                # "dirichlet" was made to give psi boundary mass (LTN
                # under-produces degenerate splits ~4x under "legacy"), but it
                # has a fatal side effect: under "dirichlet" this class decodes
                # Beta concentrations and scores counts with
                # betabinom_tree_loglik -- the SAME function TreeDMVAE uses --
                # so `tree` STOPS BEING A LOGISTIC-TREE-NORMAL and becomes a
                # Dirichlet-tree multinomial. The model named LTN has to be
                # LTN; if LTN is worse than DTM that is the finding, not
                # something to fix by turning LTN into DTM.
                #
                # Worse, it silently killed the covariance axis: under
                # "dirichlet"/"gaussian" with psi_eps_to_mlp=False the realized
                # eps never reaches the decoder, so psi_cov (diag / lowrank /
                # full / glasso, and every glasso_lambda) could not move the
                # generative distribution at all. Measured: with a silent
                # config, max|props(eps=0) - props(eps=5)| was exactly 0.0.
                #
                # "legacy" is psi = mu_psi(z) + eps, eps ~ N(0, Sigma) -- the
                # model thesis.tex sec 2.2.2 defines, stochastic given z (eps is
                # a genuine drawn latent, NOT a point decoder), with Sigma the
                # thing psi_cov names. A config that states psi_dist itself is
                # untouched either way, and checkpoint reload is unaffected:
                # _psi_flags_from_state_dict reads the flag off the saved
                # weights whenever the config is silent.
                "psi_dist": cfg.get("psi_dist", "legacy"),
                # Default flipped BACK to False on 2026-09-04: eps's posterior
                # is a learned read of the real sample (psi_residual.posterior
                # runs on the same encoder hidden state h that produces u), so
                # routing it into the (a,b)/mean head reopens a second
                # encoder->decoder channel around the z bottleneck. Measured
                # directly: turning it on inflates kl_eps 44x-195x on every
                # LTN cell tried, for a reconstruction change of a few nats out
                # of a ~1e8-scale term -- the model pays real KL for a channel
                # it does not use productively. z-only is the sound default.
                "psi_eps_to_mlp": cfg.get("psi_eps_to_mlp", False),
                # "LTN with a Poisson start": model N instead of conditioning
                # on it, composition untouched. Off unless a config asks.
                **_poisson_depth_extras(cfg),
                }
    if model_type == "flat":
        # FlatVAE's eps-equivalent latent + output distribution -- see that
        # class's constructor docstring. All off-by-default, so a legacy
        # "flat" config (silent about every one of these) is bit-identical.
        # "flat"-only for the same reason psi_dist is "tree"-only: dm_flat
        # and ln_cov each already have their own mechanism.
        return {
                # Default flipped 2026-09-02, alongside psi_dist above: FlatVAE
                # was a pure point decoder (props = softmax(dec_logits(z)),
                # fully deterministic given z) despite the "LN" = Logistic
                # Normal name. Turning this on is the master switch -- without
                # it logit_dist/logit_eps_to_mlp below are inert. A config that
                # names logit_explicit_effects itself is untouched.
                "logit_explicit_effects": cfg.get("logit_explicit_effects", True),
                "logit_noise_rank": cfg.get("logit_noise_rank", 8),
                "logit_cov": cfg.get("logit_cov", "lowrank"),
                "glasso_lambda": cfg.get("glasso_lambda", 10.0),
                "logit_hetero": cfg.get("logit_hetero", False),
                # "legacy" for the same reason as tree's psi_dist above,
                # applied consistently across both families: logits = mu(z) +
                # eps, eps ~ N(0, Sigma) IS the logistic-normal of thesis.tex
                # sec 2.2.1, and it is the only mode in which logit_cov
                # (diag / lowrank / full / glasso) reaches the composition.
                # Note logit_explicit_effects stays True above -- a POINT
                # decoder is not an LN either, which is what the 2026-09-02
                # change correctly fixed; only the output distribution is
                # reverted, not the stochasticity.
                "logit_dist": cfg.get("logit_dist", "legacy"),
                # Default flipped BACK to False on 2026-09-04 -- see
                # psi_eps_to_mlp's comment above; identical reasoning and
                # identical measured effect (kl_eps inflates without a
                # reconstruction benefit) apply here.
                "logit_eps_to_mlp": cfg.get("logit_eps_to_mlp", False),
                # "LN with a Poisson start" -- see the tree branch above.
                **_poisson_depth_extras(cfg),
                }
    if model_type == "ln_cov":
        # TREE-FREE: the FLAT_CLS path takes no psi_* kwargs, so this is the only
        # route by which the covariance mode reaches it. (ltn_cov is a TREE_CLS
        # model and gets these from build_vae's psi_* block instead -- returning
        # them here too would be a duplicate-keyword TypeError.)
        return {"psi_cov": cfg.get("psi_cov", "diag"),
                "glasso_lambda": cfg.get("glasso_lambda", 10.0),
                # sizes psi_cov="lowrank" only; inert for diag/full/glasso.
                # The TREE_CLS branch of build_vae already passes this to
                # ltn_cov, so only the FLAT_CLS sibling needs it here.
                # (pln is NOT here: it subclasses FlatVAE, so it takes the
                # logit_* block above, not ln_cov's psi_cov one.)
                "psi_noise_rank": cfg.get("psi_noise_rank", 8)}
    return {}


def _init_log_rate(cfg: dict, bundle: dict) -> float:
    """log of the cohort's mean sequencing depth, for any modelled log rate.

    Only a starting point, and only for the PLN family and the
    ``poisson_depth`` ablation: the head's bias starts here so the Poisson term
    does not have to travel several orders of magnitude before it fits anything
    (cMD depths are ~4e7, HMC's ~4e4).  Read from the real depth pool when the
    cohort has one, otherwise from the fixed ``count_depth``.  ``PLNVAE``
    additionally spreads it over the K taxa (``- log K``), since there the log
    rate is per taxon rather than for the total.
    """
    import math
    pool, pool_n = bundle.get("batch_depth_pool"), bundle.get("batch_depth_pool_n")
    if pool is not None and pool_n is not None and float(pool_n.sum()) > 0:
        mean_depth = float(pool.sum() / pool_n.sum().clamp_min(1))
    else:
        cd = cfg["count_depth"]
        mean_depth = float(cd) if not isinstance(cd, str) else 100_000.0
    return math.log(max(mean_depth, 1.0))


def _tree_masks(cfg: dict, bundle: dict):
    """(left_mask, parent_mask) for a tree model, honouring the tip-shuffle
    control.

    ``shuffle_tree_tips`` is an EXACT shape-matched control: the real
    phylogeny's topology with its TIP LABELS PERMUTED.  Identical depth
    profile, node sizes and split cardinalities; zero phylogenetic signal.
    Permuting the leaf columns of both masks by the same permutation relabels
    tips and nothing else.  This is the clean "does phylogeny carry
    information?" test -- the caterpillar control confounds that with tree
    SHAPE (its depth is K-1 against a phylogeny's ~log2(K)).
    """
    if not cfg.get("shuffle_tree_tips", False):
        return bundle["left_mask"], bundle["parent_mask"]
    g = torch.Generator().manual_seed(
        int(cfg.get("tree_seed", cfg.get("seed", 0))))
    perm = torch.randperm(int(bundle["K"]), generator=g)
    return (bundle["left_mask"][:, perm].contiguous(),
            bundle["parent_mask"][:, perm].contiguous())


def build_vae(model_type: str, cfg: dict, bundle: dict, n_subjects=None):
    """Instantiate a fresh VAE-family model from a config + bundle.  Shared by
    ``experiments/train_treevae.py`` and ``build_model`` below so training and
    checkpoint reload can never drift apart.

    ``cfg["decoder"]`` is ``"mlp"`` (default, the neural decoder) or ``"none"``
    (treevae.nodec: z is the likelihood's parameter vector, so the latent is
    sized to it here, overriding ``latent_dim``)."""
    decoder = cfg.get("decoder", "mlp")
    if decoder == "mlp":
        model = _build_vae(model_type, cfg, bundle, n_subjects)
    elif decoder == "none":
        from .nodec import decoder_free_dim, make_decoder_free
        cfg = dict(cfg, latent_dim=decoder_free_dim(model_type, bundle))
        model = make_decoder_free(_build_vae(model_type, cfg, bundle, n_subjects), model_type)
    else:
        raise ValueError(f"decoder must be 'mlp' or 'none', got {decoder!r}")
    # Generation-only: emit the composition itself instead of a count draw
    # (model.emit_counts). Not a parameter; never touches training.
    model.direct_compositions = bool(cfg.get("gen_direct_compositions", False))
    # Training-only: pseudocount c on absent taxa in LTN's likelihood target
    # (TreeRatioVAE.elbo). Refused where that branch is not the likelihood.
    pc = float(cfg.get("zero_pseudocount", 0.0) or 0.0)
    if pc:
        if model_type != "tree" or getattr(model, "psi_dist", "legacy") == "dirichlet":
            raise ValueError("zero_pseudocount is implemented for LTN (model 'tree', "
                             f"psi_dist legacy/gaussian) only, not {model_type!r}")
        if pc < 0:
            raise ValueError(f"zero_pseudocount must be >= 0, got {pc}")
    model.zero_pseudocount = pc
    # Training-only: extra weight on LTN's output-residual KL (TreeRatioVAE.elbo);
    # 1.0 = the plain ELBO. eta_kl_anneal = [w0, epochs] (train_treevae.py) moves
    # it linearly from w0 to 1 instead.
    eta_w = float(cfg.get("eta_kl_weight", 1.0))
    if (eta_w != 1.0 or cfg.get("eta_kl_anneal")) and (
            model_type != "tree" or getattr(model, "psi_residual", None) is None):
        raise ValueError("eta_kl_weight / eta_kl_anneal need LTN's output residual "
                         "(model 'tree' with psi_explicit_effects)")
    model.eta_kl_weight = eta_w
    # Missing metadata identifies historical checkpoints, whose beta applied
    # jointly to latent and likelihood-level variational KLs.
    model.beta_scope = cfg.get("beta_scope", "joint")
    if model.beta_scope not in ("u", "joint"):
        raise ValueError("beta_scope must be 'u' or 'joint'")
    # Numerics only: compute the per-sample Sigma(z) KL in float64 via Cholesky
    # (model._lowrank_diag_kl_batched). Same quantity; needed at full rank on HMC.
    if cfg.get("hetero_f64"):
        mods = [getattr(model, a, None) for a in ("psi_residual", "logit_residual")]
        mods = [r for r in mods if type(r).__name__ == "HeteroLowRankCov"]
        if not mods:
            raise ValueError("hetero_f64 needs a heteroscedastic residual (psi_hetero / logit_hetero)")
        for r in mods:
            r.stable_f64 = True
    return model


def _build_vae(model_type: str, cfg: dict, bundle: dict, n_subjects=None):
    """build_vae's construction, before any decoder-free conversion."""
    # A fitted prior and free_bits are mutually exclusive: the per-dimension KL
    # floor presumes a factorised N(0, I) to floor AGAINST. The constructors
    # check this too, but they cannot be the only guard -- TreeDMVAE and the PLN
    # classes assign self.free_bits AFTER super().__init__(), so the check there
    # reads 0.0 for exactly the families most likely to set it. Here both values
    # come straight from the config, so the check always fires.
    _uprior = cfg.get("u_prior", "standard")
    if _uprior not in ("standard",) and float(cfg.get("free_bits", 0.0)):
        raise ValueError(
            f"u_prior={_uprior!r} cannot be combined with "
            f"free_bits={cfg.get('free_bits')}: the free-bits floor clamps a "
            "per-dimension KL against a factorised standard normal, which a "
            "fitted/mixture prior does not provide. Set free_bits=0.")
    common = common_kwargs(cfg, bundle, n_subjects=n_subjects)
    extras = model_extras(model_type, cfg)
    # VampPrior is a CLASS WRAPPER, not a constructor argument (it replaces the
    # u-prior KL term and the prior draw), so it is applied to whichever class
    # the dispatch below selects rather than passed down with the other kwargs.
    if _uprior in ("vamp", "vamp_dirichlet"):
        from .vamp_prior import with_dirichlet_vamp_prior, with_vamp_prior
        _vkw = _vamp_kwargs(cfg, bundle)
        def _wrap(cls, kw):
            wrapper = (with_vamp_prior if _uprior == "vamp"
                       else with_dirichlet_vamp_prior)
            return wrapper(cls), dict(kw, **_vkw)
    else:
        def _wrap(cls, kw):
            return cls, kw
    if model_type in PLN_MODELS or extras.get("poisson_depth"):
        # Both the PLN family and the poisson_depth ablation start their log
        # rate at the cohort's own mean depth (see _init_log_rate).
        extras = dict(extras, init_log_rate=cfg.get(
            "init_log_rate", _init_log_rate(cfg, bundle)))
    if model_type in PLN_MODELS:
        # The PLN family takes NO psi_*/logit_* output-head kwargs: PLN's
        # covariance is phi_cov over the K log-rates and PLN-Tree's is the
        # chain's own per-level kernel, both already resolved in `extras`.
        if model_type == "pln_tree":
            left_mask, parent_mask = _tree_masks(cfg, bundle)
            cls, kw = _wrap(PLNTreeVAE, dict(extras, **common))
            return cls(n_nodes=bundle["n_nodes"], left_mask=left_mask,
                       parent_mask=parent_mask, **kw)
        cls, kw = _wrap(PLNVAE, dict(extras, **common))
        return cls(**kw)
    if model_type in TREE_CLS:
        left_mask, parent_mask = _tree_masks(cfg, bundle)
        n_nodes = bundle["n_nodes"]
        # LTN'S DEFAULT IS A STOCHASTIC psi (changed 2026-08-23).  `tree` models
        # the tree-log-ratio transformed composition as an MVN whose mean AND
        # low-rank covariance are both estimated:
        #     psi = mu_psi(z) + eps,   eps ~ N(0, L L^T + diag(d))
        # Previously psi was mu_psi(z) exactly, so "LTN" was a bottlenecked point
        # decoder rather than a logistic-tree-normal: the generated cloud's
        # effective rank was capped at latent_dim (5.14 at L=8 against a real
        # 25-32) and per-sample dispersion had to be faked by the zero-inflation
        # gate.  The conjugate siblings never had this problem -- TreeDMVAE
        # decodes (a, b) from z and DRAWS theta ~ Beta(a, b), so p | z is
        # stochastic there.  This puts the two families on the same footing.
        #
        # SCOPED TO `tree`. dm_tree gets dispersion from the Beta draw and
        # ltn_cov already carries its own psi-space covariance.
        # Which class supplies the "z parameterises a DISTRIBUTION" contract.
        # For `tree` it is the psi residual itself, so it is on unless a config
        # deliberately ablates it; `dm_tree` (theta ~ Beta(a(z), b(z))) and
        # `ltn_cov` (its own node covariance) already have one and pin the
        # residual off in their own constructors, so asking for it here would
        # double-count.
        psi_explicit = cfg.get("psi_explicit_effects",
                               model_type in PSI_RESIDUAL_IS_THE_NOISE)
        # The additive per-node batch embedding rides on the same flag, and must
        # NOT come along with the new default: the decoder is covariate-free by
        # contract, which is what makes decoding u an EXACT batch-free view, so
        # batch keeps reaching psi only through the u->z residual.  A config that
        # asks for psi_explicit_effects ITSELF keeps the historical True default,
        # leaving the 36 existing configs that do so bit-identical.
        psi_cov_effect = cfg.get("psi_cov_effect",
                                 "psi_explicit_effects" in cfg)
        cls, kw = _wrap(TREE_CLS[model_type], dict(extras, **common))
        return cls(
            n_nodes=n_nodes, left_mask=left_mask,
            parent_mask=parent_mask,
            psi_explicit_effects=psi_explicit,
            psi_noise_rank=cfg.get("psi_noise_rank", 8),
            psi_cov=cfg.get("psi_cov", "lowrank"),
            glasso_lambda=cfg.get("glasso_lambda", 10.0),
            psi_cov_effect=psi_cov_effect,
            psi_hetero=cfg.get("psi_hetero", False),
            psi_iso_weight=cfg.get("psi_iso_weight", 0.0),
            node_branch_length=bundle.get("node_branch_length"),
            branch_length_prior=cfg.get("branch_length_prior", False),
            branch_length_power=cfg.get("branch_length_power", 1.0),
            **kw)
    if model_type in FLAT_CLS:
        cls, kw = _wrap(FLAT_CLS[model_type], dict(extras, **common))
        return cls(**kw)
    raise ValueError(f"{model_type!r} is not a VAE-family model "
                     f"({sorted(TREE_CLS) + sorted(FLAT_CLS)})")


def _vamp_kwargs(cfg: dict, bundle: dict) -> dict:
    """n_pseudo / pseudo_cov / pseudo_counts for ``with_vamp_prior``.

    The pseudo-inputs are initialised from REAL rows of the cohort, drawn with a
    fixed seed so a rebuild (checkpoint reload) picks the same rows; their values
    are overwritten by the checkpoint's own ``vamp.pseudo`` on load, so the draw
    only has to be shape-stable, not value-stable. Raw counts are handed over and
    the model turns them into encoder features with its own ``_feature``, which
    is what keeps the mixture in the same space the encoder actually reads.
    """
    import torch
    n_pseudo = int(cfg.get("n_pseudo", 100))
    counts = bundle["dataset"].counts
    n = counts.shape[0]
    if n < n_pseudo:
        raise ValueError(
            f"n_pseudo={n_pseudo} exceeds the cohort's {n} samples; "
            "VampPrior needs one real row per mixture component.")
    g = torch.Generator().manual_seed(int(cfg.get("seed", 0)))
    idx = torch.randperm(n, generator=g)[:n_pseudo]
    return dict(n_pseudo=n_pseudo,
                pseudo_cov=cfg.get("pseudo_cov", "marginal"),
                pseudo_counts=counts[idx])


#: model types whose psi-residual weights live under ``psi_residual.*`` /
#: ``psi_cov_effect.*`` -- i.e. TreeRatioVAE and the subclasses that do not
#: override the residual with a covariance of their own.
_PSI_RESIDUAL_CLS = ("tree", "dm_tree")


def _legacy_poisson_root(mtype: str, state_dict) -> "str | None":
    """Is this checkpoint a PRE-2026-09-08 ``pln``/``pln_tree`` run?

    Those two names used to mean "LN/LTN plus a scalar log-total head", which
    is now ``poisson_depth=True`` on ``flat``/``tree`` (see
    ``POISSON_DEPTH_MODELS``); they now mean the published PLN / PLN-Tree
    models in pln.py, which have neither ``dec_logits``/``dec_psi`` nor a
    ``total.*`` head.  The two are told apart by the weights themselves rather
    than by a date or a config flag: a legacy run carries the LN/LTN output
    head AND ``total.*``, a new one carries ``dec_phi.*`` (PLN) or ``trans.*``
    (PLN-Tree).  Returns the model type to rebuild as, or None.

    Same mechanism, and same reason, as ``_psi_flags_from_state_dict``: a
    default that has moved must not make an existing checkpoint unloadable.
    """
    if mtype not in ("pln", "pln_tree"):
        return None
    keys = list(state_dict)
    if any(k.startswith(("dec_phi.", "trans.", "root_prior.")) for k in keys):
        return None                                   # a real PLN-family run
    has_total = any(k.startswith("total.") for k in keys)
    head = "dec_psi." if mtype == "pln_tree" else "dec_logits."
    if has_total and any(k.startswith(head) for k in keys):
        return "tree" if mtype == "pln_tree" else "flat"
    return None


def _uz_flags_from_state_dict(cfg: dict, state_dict) -> dict:
    """Pin FiLMUZ's ``u_proj`` to what the CHECKPOINT actually contains.

    ``FiLMUZ`` gained a learned linear projection of u_n on 2026-09-08 (the
    LayerNorm input; z_base is untouched). ``build_model`` raises on any
    state-dict mismatch, so every film run trained before that -- 255 configs
    across this repo, 30 of them in the section-3.3.1 sweep alone -- would fail
    to reload against the new default. Detecting the absence of ``u_proj.*`` and
    rebuilding without it keeps those checkpoints loadable and scoreable.

    Same mechanism as ``_psi_flags_from_state_dict``: the saved weights are the
    authority whenever the config is silent, so a default that moves later
    cannot strand what is already on disk. Only ``film`` is touched; every other
    conditioner ignores the key.
    """
    if cfg.get("uz_type") != "film":
        return cfg
    uz_kwargs = dict(cfg.get("uz_kwargs") or {})
    if "u_proj" in uz_kwargs:
        return cfg                      # an explicit config wins, as everywhere
    has_proj = any(k.endswith("u_proj.weight") for k in state_dict)
    if not has_proj:
        uz_kwargs["u_proj"] = False
        cfg = dict(cfg, uz_kwargs=uz_kwargs)
    return cfg


def _psi_flags_from_state_dict(model_type: str, cfg: dict, state_dict) -> dict:
    """Pin the psi-residual / logit-residual / output-distribution flags to
    what the CHECKPOINT actually contains.

    ``build_vae``'s defaults are allowed to change over time -- LTN's psi went
    from deterministic to a drawn MVN on 2026-08-23 -- but ``build_model``
    raises on any state-dict mismatch, so a checkpoint trained under the old
    default (no ``psi_residual.*`` weights) would fail to reload against the new
    one.  Reading the flags off the saved weights makes reload exact whichever
    default was in force at training time.  Configs that state the flags
    explicitly are left untouched.

    Extended for TreeRatioVAE's ``psi_dist`` and FlatVAE's
    ``logit_explicit_effects``/``logit_dist``, on top of the original
    ``psi_explicit_effects``/``psi_cov_effect`` pair. Each new block is
    STRICTLY scoped to its own single ``model_type`` ("tree" / "flat")  --
    never to ``dm_tree``/``dm_flat`` (which have their OWN, unrelated
    ``dec_ab``/``dec_alpha`` heads that would collide if this inference ran
    for them too: e.g. a dm_tree checkpoint ALWAYS has ``dec_ab.*`` weights,
    so naively checking for that prefix without the model_type guard would
    misinfer ``psi_dist="dirichlet"`` for every dm_tree checkpoint and crash
    TreeDMVAE's own ``__init__`` when it tries to read ``self.dec_psi``,
    which TreeRatioVAE's psi_dist="dirichlet" branch would already have
    deleted) and never to ``ltn_cov``/``ln_cov`` (their own, independent
    ``psi_cov``/``elbo``/``_gated_props`` overrides never look at
    ``psi_dist``/``logit_dist`` at all, so inferring them would be silently
    inert at best and is skipped entirely for clarity).
    """
    out = dict(cfg)

    if model_type in _PSI_RESIDUAL_CLS:
        if "psi_explicit_effects" not in cfg:
            out["psi_explicit_effects"] = any(
                k.startswith("psi_residual.") for k in state_dict)
        if "psi_cov_effect" not in cfg:
            out["psi_cov_effect"] = any(
                k.startswith("psi_cov_effect.") for k in state_dict)

    # psi_eps_to_mlp/logit_eps_to_mlp do NOT add a new submodule (no new key
    # prefix to check) -- they only WIDEN the input of an EXISTING head
    # (dec_ab / dec_psi / dec_alpha / dec_logits), so key presence can't
    # reveal them. Instead compare that head's saved weight width against
    # cfg["hidden"]: cond_dim = hidden (+ n_nodes/K iff eps_to_mlp was True at
    # save time), so a width strictly greater than hidden means it was.
    hidden = cfg.get("hidden")

    if model_type == "tree":
        eff_psi_dist = cfg.get("psi_dist")
        if eff_psi_dist is None:
            if any(k.startswith("dec_ab.") for k in state_dict):
                eff_psi_dist = "dirichlet"
            elif any(k.startswith("psi_out_cov.") for k in state_dict):
                eff_psi_dist = "gaussian"
            else:
                eff_psi_dist = "legacy"
            out["psi_dist"] = eff_psi_dist
        if "psi_eps_to_mlp" not in cfg:
            # "legacy" REJECTS psi_eps_to_mlp outright (TreeRatioVAE.__init__),
            # so this branch must resolve to an explicit False here -- leaving
            # the key unset would fall through to model_extras()'s own
            # default, which is True as of 2026-09-02 and would then crash
            # reloading every checkpoint trained before psi_dist existed at
            # all (every "legacy" run on disk). Only "gaussian"/"dirichlet"
            # checkpoints need the weight-width inference below.
            if eff_psi_dist == "legacy":
                out["psi_eps_to_mlp"] = False
            elif hidden is not None:
                head_key = ("dec_ab.weight" if eff_psi_dist == "dirichlet"
                           else "dec_psi.weight")
                if head_key in state_dict:
                    out["psi_eps_to_mlp"] = bool(
                        state_dict[head_key].shape[1] > hidden)

    if model_type == "flat":
        eff_logit_explicit = cfg.get("logit_explicit_effects")
        if eff_logit_explicit is None:
            eff_logit_explicit = any(
                k.startswith("logit_residual.") for k in state_dict)
            out["logit_explicit_effects"] = eff_logit_explicit
        eff_logit_dist = cfg.get("logit_dist")
        if eff_logit_dist is None and eff_logit_explicit:
            if any(k.startswith("dec_alpha.") for k in state_dict):
                eff_logit_dist = "dirichlet"
                out["logit_dist"] = eff_logit_dist
            elif any(k.startswith("logit_out_cov.") for k in state_dict):
                eff_logit_dist = "gaussian"
                out["logit_dist"] = eff_logit_dist
            else:
                # logit_residual weights but NEITHER head => the additive
                # mode. Set explicitly rather than falling through to
                # model_extras' default, so reload stays exact whichever way
                # that default is pointing (it has now moved twice).
                eff_logit_dist = "legacy"
                out["logit_dist"] = eff_logit_dist
        if "logit_eps_to_mlp" not in cfg:
            # Same reasoning as psi_eps_to_mlp above: FlatVAE.__init__ REJECTS
            # logit_eps_to_mlp when logit_explicit_effects=False (no eps to
            # route), so every point-decoder checkpoint (every LN run trained
            # before 2026-09-02, i.e. almost the entire historical fleet) must
            # resolve to an explicit False here, not fall through to
            # model_extras()'s new True default.
            if not eff_logit_explicit or eff_logit_dist == "legacy":
                # "legacy" REJECTS logit_eps_to_mlp outright (eps is already
                # added directly), so it must resolve to an explicit False --
                # mirrors the psi_eps_to_mlp branch above exactly.
                out["logit_eps_to_mlp"] = False
            elif hidden is not None and eff_logit_dist in ("gaussian", "dirichlet"):
                head_key = ("dec_alpha.weight" if eff_logit_dist == "dirichlet"
                           else "dec_logits.weight")
                if head_key in state_dict:
                    out["logit_eps_to_mlp"] = bool(
                        state_dict[head_key].shape[1] > hidden)

    return out


def build_model(ckpt: dict, bundle: dict, device=None):
    """Reconstruct a generator from a saved checkpoint + its data bundle.

    Dispatches on ckpt['model_type'] and loads the saved weights.  All expose the
    same ``generate(batch_id, n, mode=..., vamp_counts=..., return_counts=True)``
    interface, so the evaluation scripts are model-agnostic.
    """
    cfg   = ckpt["config"]
    mtype = ckpt.get("model_type", "tree")
    n_subjects = ckpt.get("n_subjects", bundle.get("n_subjects", 0))

    legacy = _legacy_poisson_root(mtype, ckpt["state_dict"])
    if legacy is not None:
        # A pre-2026-09-08 pln/pln_tree run: LN/LTN plus a log-total head.
        # Rebuild it as exactly that, so the checkpoint stays loadable and is
        # labelled as the ablation it is rather than as the published model.
        mtype = legacy
        cfg = dict(cfg, poisson_depth=True)

    if mtype in TREE_CLS or mtype in FLAT_CLS:
        model = build_vae(mtype,
                          _uz_flags_from_state_dict(
                              _psi_flags_from_state_dict(mtype, cfg,
                                                         ckpt["state_dict"]),
                              ckpt["state_dict"]),
                          bundle, n_subjects=n_subjects)
    elif mtype == "mbgan":
        model = MBGAN(
            noise_dim=cfg.get("noise_dim", 32), emb_dim=cfg.get("emb_dim", 16),
            hidden=cfg["hidden"], n_layers=cfg["n_layers"],
            gp_lambda=cfg.get("gp_lambda", 10.0), n_critic=cfg.get("n_critic", 5),
            K=bundle["K"], n_batches=bundle["n_batches"],
            unconditional=is_unconditional(cfg) or int(bundle["n_batches"]) <= 1,
            count_depth=cfg["count_depth"],
            batch_depth_pool=bundle.get("batch_depth_pool"),
            batch_depth_pool_n=bundle.get("batch_depth_pool_n"))
    else:
        raise ValueError(f"unknown model_type {mtype!r}")

    # strict=False keeps checkpoints without a learned pz_scale loadable; pz_scale
    # only affects the ELBO, never generation/eval, so the default is safe.
    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
    extra = [k for k in (list(missing) + list(unexpected)) if k != "pz_scale"]
    if extra:
        raise RuntimeError(f"checkpoint mismatch beyond pz_scale: "
                           f"missing={list(missing)} unexpected={list(unexpected)}")
    if device is not None:
        model = model.to(device)
    model.eval()
    return model
