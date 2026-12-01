#!/usr/bin/env python
"""Preflight every section-3.3.1 config BEFORE submitting the array.

TWO jobs. First, will it RUN: build the model, one ``elbo()`` + ``backward()``
and one ``generate(mode="prior")`` per config, so a config that cannot
construct is caught here in minutes instead of after a SLURM array has burned
through it.

Second, and the reason this is not just a smoke test: is each cell ACTUALLY THE
LIKELIHOOD ITS NAME CLAIMS. That is not rhetorical -- under the loader defaults
in force between 2026-09-02 and 2026-09-05, ``model="tree"`` decoded Beta
concentrations and scored counts with ``betabinom_tree_loglik``, the same
function DTM uses, so an "LTN" cell WAS a DTM cell; and the residual eps was
drawn, charged a KL and then discarded, which silently flattened the entire
covariance axis. Neither failure shows up as an error. ``audit_identity``
below therefore asserts, per family:

  LTN  (tree)     psi = mu(z) + eps, tree-binomial cascade (dec_psi, no dec_ab)
  LN   (flat)     logits = mu(z) + eps, flat softmax/Multinomial
  PLN  (pln)      phi = mu(z) + eps over the K taxon LOG-RATES, Poisson counts;
                  no composition head and NO scalar log-total head -- the total
                  is sum_k exp(phi_k) of the same phi, which is exactly what
                  separates the published model from the Poisson-start ablation
  PLNT (pln_tree) a latent Markov chain down the tree LEVELS with a Poisson
                  root (arXiv 2406.17361): transitions + a backward amortized
                  posterior, no dec_psi and no scalar log-total head
  DTM  (dm_tree)  Beta-Binomial per node (dec_ab), NO psi residual
  DM   (dm_flat)  Dirichlet-Multinomial (dec_alpha), NO logit residual

and for every ``poisson_depth`` cell, that the log-total head is present
EXACTLY when the config asks for it -- the one thing that separates such a cell
from its own reference cell. Since 2026-09-08 that covers dm_tree/dm_flat as
well as tree/flat: DM and DTM condition on N like LN/LTN do, so the head is
meaningful for them; only pln/pln_tree, which derive N themselves, refuse it.

plus, for every family: the residual eps genuinely moves the generated
composition, the requested covariance really is the module that got built, the
decoder is covariate-free (batch reaches the composition only through u->z),
and the gate is off.

cMD cohorts are checked against their REAL bundle (loaded once per cohort and
cached, so the tree prune is paid four times, not 176).  HMC is checked against
a shape-matched synthetic bundle: building the real one is a two-pass scan of a
168k x 4,680 table, which is the cluster's job, not a preflight's -- every model
kwarg this sweep varies depends on shapes (K, n_nodes, n_batches, depth pool)
and not on the values in them.

    python experiments/preflight_sec331.py
    python experiments/preflight_sec331.py --config-dir configs/treevae/sec331/cmd
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch                                                    # noqa: E402

from treevae.loader import build_vae, bundle_signature, load_bundle  # noqa: E402

#: shape-matched stand-in for the HMC bundle (K/n_batches from the hmc_qc cohort
#: as Table 3.1 reports it; only the SHAPES are load-bearing here).
HMC_SHAPE = dict(K=130, n_batches=213, n_rows=512)


def synthetic_bundle(K, n_batches, n_rows, seed=0):
    g = torch.Generator().manual_seed(seed)
    # A BALANCED binary tree, not the caterpillar this used to build. Only
    # shapes are load-bearing here, but a caterpillar's shape is wrong in a way
    # that matters to PLN-Tree: it has exactly ONE split per level, so every
    # chain transition is one-dimensional, `chain_cov` diag/lowrank/full all
    # collapse to the same module, and the covariance axis becomes unverifiable
    # (it silently produced three IDENTICAL parameter counts). A real phylogeny
    # is ~log2(K) deep with up to ~32 nodes per level; a balanced tree matches
    # that, so the audit below actually exercises what it claims to.
    from treevae.tree import build_balanced_tree, build_transform_matrices
    taxa = [f"t{i}" for i in range(K)]
    left, parent, _order, _bl = build_transform_matrices(
        build_balanced_tree(taxa), taxa)
    props = torch.distributions.Dirichlet(torch.ones(K)).sample((n_rows,))
    depth = torch.randint(20_000, 60_000, (n_rows,), generator=g).float()
    from treevae.tree import sample_counts
    counts = sample_counts(props, depth=depth)
    b_n = torch.randint(0, n_batches, (n_rows,), generator=g)
    pool = torch.zeros(n_batches, n_rows)
    pool_n = torch.ones(n_batches, dtype=torch.long)
    for b in range(n_batches):
        d = depth[b_n == b]
        if len(d) == 0:
            d = depth[:1]
        pool[b, :len(d)] = d
        pool_n[b] = len(d)

    class _DS:
        pass
    ds = _DS()
    ds.counts, ds.b_n = counts, b_n
    return dict(dataset=ds, K=K, n_batches=n_batches, n_nodes=K - 1,
                left_mask=left, parent_mask=parent, b_n=b_n,
                batch_taxon_present=(torch.rand(n_batches, K, generator=g) > .2).float(),
                batch_taxon_prev=torch.rand(n_batches, K, generator=g).clamp(.05, .95),
                batch_depth_pool=pool, batch_depth_pool_n=pool_n,
                n_subjects=n_rows)


#: model_type -> (must-have attrs, must-NOT-have attrs, residual attr, dist attr,
#: covariance config key). The must-not list is what makes each check
#: DISCRIMINATING rather than merely descriptive: dec_ab is DTM's head, so an
#: LTN that has one is a DTM.
IDENTITY = {
    "tree":     (["dec_psi"], ["dec_ab", "dec_alpha", "dec_phi", "trans"],
                 "psi_residual", "psi_dist", "psi_cov"),
    "flat":     (["dec_logits"], ["dec_alpha", "logit_out_cov", "dec_phi", "trans"],
                 "logit_residual", "logit_dist", "logit_cov"),
    # PLN's residual lives on the LOG-RATES, so it has no *_dist axis at all:
    # there is one output distribution (Poisson) and no default that could
    # silently turn it into another family.
    "pln":      (["dec_phi"], ["dec_logits", "dec_psi", "dec_alpha", "dec_ab",
                               "total", "trans"],
                 "phi_residual", None, "phi_cov"),
    # PLN-Tree has no output HEAD at all -- psi comes out of the chain -- so it
    # is identified by the chain modules and by their absence elsewhere.
    "pln_tree": (["trans", "root_prior", "post", "root_post", "rnn"],
                 ["dec_psi", "dec_ab", "dec_alpha", "dec_phi", "total",
                  "psi_residual", "logit_residual"],
                 None, None, "chain_cov"),
    "dm_tree":  (["dec_ab"], ["dec_psi", "dec_alpha", "dec_phi", "trans"],
                 None, None, None),
    "dm_flat":  (["dec_alpha"], ["dec_psi", "dec_ab", "dec_phi", "trans"],
                 None, None, None),
}

COV_CLASS = {"diag": "DiagNodeCov", "lowrank": "_PsiResidual",
             "glasso": "GLassoNodeCov", "full": "GLassoNodeCov"}

#: every covariance config key in the catalogue. Each family runs exactly one
#: of these and IGNORES (or, for the PLN classes, merely falls back to) the
#: rest, so naming a second one is a config that does not say what it runs.
COV_KEYS = {"psi_cov", "logit_cov", "phi_cov", "chain_cov"}


def audit_chain(model, cfg, bundle):
    """PLN-Tree-specific identity checks: is this actually the published model?

    The three things that make it PLN-Tree rather than "LTN with a Poisson
    start" are that the latent is a chain OVER LEVELS, that its first layer is
    the absolute total and PROPAGATES into the composition, and that inference
    runs backward through that chain.  Each is asserted, not assumed.
    """
    bad = []
    want_cov = cfg.get("chain_cov", cfg.get("psi_cov", "diag"))
    got = {t.cov for t in model.trans if t.n_out > 1}
    if got and got != {want_cov}:
        bad.append(f"chain_cov={want_cov!r} built transitions with cov={sorted(got)}")
    if not got and want_cov != "diag":
        # Every transition is one-dimensional, so a 1x1 covariance is all there
        # is and lowrank/full cannot differ from diag. On a real phylogeny this
        # never happens (levels carry up to ~32 nodes); it does on a caterpillar,
        # where it would make the covariance axis measure nothing at all.
        bad.append(f"chain_cov={want_cov!r} cannot be expressed: every level "
                   "has a single split, so the covariance axis is degenerate "
                   "on this tree")

    # Level structure: every interior node emitted exactly once, and each level's
    # state is [psi/2, -psi/2] per parent (the paper's identifiability
    # projection). A mismatch here would silently mis-assign log-odds to nodes.
    n_emitted = sum(model.split_dim)
    if n_emitted != int(bundle["n_nodes"]):
        bad.append(f"the chain emits {n_emitted} splits for "
                   f"{int(bundle['n_nodes'])} interior nodes")
    if any(model.level_dim[i + 1] != 2 * model.split_dim[i]
           for i in range(len(model.trans))):
        bad.append("level state layout is not [psi/2, -psi/2] per parent")

    # The root log-rate must reach the first split: that coupling of total and
    # composition is exactly what the scalar-total ablation does NOT have.
    h_dec = model.dec(torch.zeros(1, cfg["latent_dim"]))
    z1 = torch.zeros(1, 1, requires_grad=True)
    g = torch.autograd.grad(
        model.trans[0].dist(torch.cat([z1, h_dec], -1)).mean.sum(), z1)[0]
    if float(g.abs().max()) == 0.0:
        bad.append("the root log-rate does not reach the first split — total "
                   "and composition are decoupled, which is the ablation, "
                   "not PLN-Tree")

    # Inference must run BACKWARD: the deeper layer conditions the shallower
    # factor. If it did not, q would be a mean-field product and the 'backward
    # Markov' structure would be decorative.
    n_rows = 4
    ds = bundle.get("dataset")
    counts = getattr(ds, "counts", None)
    counts = None if counts is None else counts[:n_rows]
    if counts is not None and model.split_dim[1:]:
        with torch.no_grad():
            embs, summ = model._observations(counts)
            h = model._enc_hidden(counts, torch.zeros(n_rows, dtype=torch.long))
            deep = torch.zeros(n_rows, model.split_dim[1])
            a = model.post[0].dist(torch.cat([deep, summ[:, 1], embs[1], h], -1)).mean
            b = model.post[0].dist(
                torch.cat([deep + 3.0, summ[:, 1], embs[1], h], -1)).mean
        if float((a - b).abs().max()) < 1e-8:
            bad.append("q(Z^l | Z^{l+1}, X) ignores the deeper layer — the "
                       "posterior is not the paper's backward chain")
    return bad


def audit_identity(model, cfg, bundle):
    """Return a list of identity violations (empty == the model is what it says)."""
    mt = cfg["model"]
    bad = []
    want, forbid, res_attr, dist_attr, cov_key = IDENTITY[mt]
    for a in want:
        if getattr(model, a, None) is None:
            bad.append(f"missing {a}")
    for a in forbid:
        if getattr(model, a, None) is not None:
            bad.append(f"has {a} — that is another family's head")

    if cfg.get("zero_inflated", True):
        bad.append("zero_inflated is on; this sweep is gate-free")
    # loss_mode is a PIN of the section-3.3.1 matrix, not a property of the
    # likelihood. A sweep that varies it on purpose (the latent-side sweep sets
    # elbo_mrvi) is not mis-specified, so this is only checked when the config
    # does not say otherwise. Everything else in this audit is a genuine
    # identity claim and stays unconditional.
    lm = cfg.get("loss_mode", "elbo")
    if lm not in ("elbo", "elbo_mrvi"):
        bad.append(f"loss_mode={lm!r} is not a known objective")

    if res_attr is not None:
        res = getattr(model, res_attr, None)
        if res is None:
            bad.append(f"{res_attr} is None — no Gaussian residual, so this is "
                       "not a logistic-(tree-)normal")
        else:
            want_cls = COV_CLASS[cfg[cov_key]]
            hetero_key = {"psi_cov": "psi_hetero", "logit_cov": "logit_hetero"}.get(cov_key)
            if hetero_key and cfg.get(hetero_key):
                # Sigma(z) is a DIFFERENT module by design -- that is what the
                # hetero arm buys. Assert it really is the heteroscedastic one
                # rather than silently accepting whatever got built.
                if type(res).__name__ != "HeteroLowRankCov":
                    bad.append(f"{hetero_key}=true but built "
                               f"{type(res).__name__}, expected HeteroLowRankCov")
            elif type(res).__name__ != want_cls:
                bad.append(f"{cov_key}={cfg[cov_key]!r} built "
                           f"{type(res).__name__}, expected {want_cls}")
        if dist_attr is not None and getattr(model, dist_attr, None) != "legacy":
            bad.append(f"{dist_attr}={getattr(model, dist_attr, None)!r}: "
                       "the additive 'legacy' mode is what makes this an LN/LTN "
                       "AND what makes the covariance reach generation")
        # eps must genuinely move the composition. A CONSTANT eps is the flat
        # family's null direction (softmax is shift-invariant), so probe with a
        # random one.
        dim = bundle["n_nodes"] if "tree" in mt or mt == "pln_tree" else bundle["K"]
        z = torch.randn(6, cfg["latent_dim"])
        sv = torch.zeros(6, dtype=torch.long)
        g = torch.Generator().manual_seed(0)
        e1 = torch.randn(6, dim, generator=g) * 2.0
        with torch.no_grad():
            torch.manual_seed(3)
            p0 = model._gated_props(z, sv, False, eps=torch.zeros(6, dim))
            torch.manual_seed(3)
            p1 = model._gated_props(z, sv, False, eps=e1)
        if float((p0 - p1).abs().max()) < 1e-6:
            bad.append("eps does NOT move the composition — the covariance axis "
                       "is inert in this configuration")
    elif mt == "pln_tree":
        bad += audit_chain(model, cfg, bundle)
    else:
        for a in ("psi_residual", "logit_residual", "phi_residual"):
            if getattr(model, a, None) is not None:
                bad.append(f"conjugate family should not carry {a}")

    # The decoder must be covariate-free -- that is what makes decoding u an
    # EXACT batch-free view. Checked STRUCTURALLY, not numerically: the only
    # covariate path into the tree decoder is psi_cov_effect, an nn.Embedding
    # that is ZERO-INITIALISED, so a numeric probe on a freshly built model
    # cannot see it and would pass a config that trains into a batch-dependent
    # decoder. (Caught exactly that way by a negative control.)
    if getattr(model, "psi_cov_effect", None) is not None:
        bad.append("psi_cov_effect is present — the decoder has a per-node "
                   "batch embedding, so it is not covariate-free")
    z = torch.randn(4, cfg["latent_dim"])
    eps_dim = {"psi_residual": bundle["n_nodes"], "logit_residual": bundle["K"],
               "phi_residual": bundle["K"]}.get(res_attr)
    kw = {} if eps_dim is None else {"eps": torch.zeros(4, eps_dim)}
    outs = []
    for b in range(min(3, int(bundle["n_batches"]))):
        with torch.no_grad():
            torch.manual_seed(11)
            outs.append(model._gated_props(
                z, torch.full((4,), b, dtype=torch.long), False, **kw))
    if len(outs) > 1 and max(float((outs[0] - o).abs().max()) for o in outs[1:]) > 1e-6:
        bad.append("the composition depends on the batch at fixed z — the "
                   "decoder is not covariate-free")

    # The covariance key is family-specific (psi_cov on the tree side,
    # logit_cov on the flat side) and the WRONG one is silently ignored, which
    # would leave the cell at the default covariance while its name claims
    # otherwise. Require the right key and forbid the other.
    if cov_key is not None:
        if cov_key not in cfg:
            bad.append(f"{mt} needs {cov_key} named explicitly; without it the "
                       "cell silently runs the default covariance")
        # Every OTHER family's covariance key is either ignored outright or (for
        # psi_cov/logit_cov on the PLN classes) accepted only as a fallback
        # alias, so carrying one alongside the real key is a config that does
        # not say what it runs.
        for other in COV_KEYS - {cov_key}:
            if other in cfg:
                bad.append(f"{mt} carries {other}, which is not the key it runs "
                           f"— that is {cov_key}={cfg.get(cov_key)!r}")

    # The scalar log-total head must be present EXACTLY when poisson_depth asks
    # for it. It is the only difference between an ltn_pois/ln_pois cell and its
    # own reference cell, and (before 2026-09-08) it was what pln/pln_tree
    # meant -- so a stray one would quietly turn a published-model cell back
    # into the ablation.
    wants_total = bool(cfg.get("poisson_depth", False))
    has_total = getattr(model, "total", None) is not None
    if wants_total != has_total:
        bad.append(f"poisson_depth={wants_total} but the log-total head is "
                   f"{'present' if has_total else 'absent'}")
    # The real contradiction is with the PLN family and ONLY the PLN family:
    # pln/pln_tree derive N from the model (N = sum_k X_k, root Poisson), so a
    # second log-total head would be a second, competing depth model. DM and
    # DTM do NOT model N -- DM is p ~ Dir(alpha), x ~ Mult(N, p) and DTM is
    # Beta-Binomial splits from a SUPPLIED root total, both conditioning on N
    # exactly as LN/LTN do -- so the head is meaningful for them.
    # Until 2026-09-08 this rejected everything but tree/flat, on the incorrect
    # ground that "dm_flat models N as part of its likelihood already"; that was
    # a scope restriction inherited from poisson_depth's LN/LTN-only plumbing,
    # not a property of the likelihood. See tests/test_poisson_root.py.
    if wants_total and mt in ("pln", "pln_tree"):
        bad.append(f"poisson_depth on {mt}: the PLN family already derives N "
                   "from its own root Poisson; a log-total head would be a "
                   "second, competing depth model")

    if mt in ("pln", "pln_tree"):
        if getattr(model, "depth_gen", None) != "empirical":
            bad.append("PLN must not also carry depth_gen='poisson'")
        if getattr(model, "gate", None) is not None:
            bad.append("the PLN family is gate-free by construction")
    return bad


def bundle_for(cfg, cache):
    """Build (and cache) this config's cohort bundle.

    Keyed on loader.bundle_signature(cfg), which includes count_depth,
    rarefy_frac, and min_rarefied_depth as well as cohort filters. The
    root-count stages vary all three, so a coarser cohort/depth key can silently
    test a rarefied config against another arm's counts.
    """
    cohort = cfg["out_dir"].split("/")[2]
    key = bundle_signature(cfg)
    if key in cache:
        return cache[key]
    if cfg.get("loader") == "hmc":
        print(f"  [{cohort} N={cfg.get('count_depth')!r}] synthetic shape-matched bundle "
              f"(K={HMC_SHAPE['K']}, {HMC_SHAPE['n_batches']} batches)")
        b = synthetic_bundle(**HMC_SHAPE)
    else:
        print(f"  [{cohort} N={cfg.get('count_depth')!r}] loading the real bundle ...", flush=True)
        b = load_bundle(cfg, ROOT)
        print(f"  [{cohort}] N={len(b['dataset'])} K={b['K']} "
              f"n_nodes={b['n_nodes']} batches={b['n_batches']}")
    cache[key] = b
    return b


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config-dir", type=Path,
                   default=ROOT / "configs" / "treevae" / "sec331")
    p.add_argument("--rows", type=int, default=256,
                   help="rows fed to the elbo/backward check")
    args = p.parse_args()

    configs = sorted(args.config_dir.rglob("*.json"))

    # ── the config SET itself, before anything is built ───────────────────
    # macOS (and every file-sync client) happily leaves "<name> 2.json"
    # duplicates behind. gold.sbatch globs *.json, so those become extra array
    # tasks -- and because a duplicate carries the ORIGINAL out_dir, two tasks
    # then train DIFFERENT models into the SAME output directory and the last
    # writer wins, silently. Observed here: 290 configs became 579, half of
    # them a superseded generation, every one of them colliding.
    bad_names = [c for c in configs if c.name != c.name.strip()
                 or " " in c.name or not c.stem.replace("_", "").replace(".", "").isalnum()]
    seen: dict[str, Path] = {}
    collisions = []
    for c in configs:
        od = json.loads(c.read_text()).get("out_dir")
        if od in seen:
            collisions.append((seen[od].name, c.name, od))
        seen[od] = c
    if bad_names or collisions:
        print("FATAL: the config set is not clean.")
        for c in bad_names:
            print(f"  unexpected filename: {c.name}  (a sync-client duplicate?)")
        for a, b, od in collisions:
            print(f"  {a!r} and {b!r} both write to {od}")
        print("\nRegenerate: rm -rf configs/treevae/sec331 && "
              "python experiments/gen_sec331_configs.py")
        sys.exit(1)
    try:
        shown = args.config_dir.relative_to(ROOT)
    except ValueError:          # a --config-dir outside the repo is fine
        shown = args.config_dir
    print(f"{len(configs)} configs under {shown}\n")
    cache, failures = {}, []
    for i, path in enumerate(configs, 1):
        cfg = json.loads(path.read_text())
        try:
            bundle = bundle_for(cfg, cache)
            ds = bundle["dataset"]
            n = min(args.rows, len(ds.counts))
            counts, s = ds.counts[:n], ds.b_n[:n]
            model = build_vae(cfg["model"], cfg, bundle,
                              n_subjects=bundle.get("n_subjects", 0))
            loss, diag = model.elbo(counts, s, beta=1.0, n_train=n,
                                    subj=torch.arange(n))
            loss.backward()
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss {float(loss)}")
            _, gen = model.generate(batch_id=0, n=8, mode="prior", return_counts=True)
            if not torch.isfinite(gen).all() or float(gen.sum()) <= 0:
                raise RuntimeError("generate() produced empty/non-finite counts")
            violations = audit_identity(model, cfg, bundle)
            if violations:
                raise RuntimeError("identity: " + "; ".join(violations))
            print(f"  [{i:3d}/{len(configs)}] OK   {path.name}  "
                  f"loss={float(loss):.4g}  params="
                  f"{sum(q.numel() for q in model.parameters()):,}")
        except Exception as exc:                                # noqa: BLE001
            print(f"  [{i:3d}/{len(configs)}] FAIL {path.name}: "
                  f"{type(exc).__name__}: {exc}")
            failures.append((path.name, f"{type(exc).__name__}: {exc}"))

    print()
    if failures:
        print(f"{len(failures)} of {len(configs)} configs FAILED preflight:")
        for name, why in failures:
            print(f"  {name}: {why}")
        sys.exit(1)
    print(f"all {len(configs)} configs preflight clean "
          f"(construct, train one step, generate, and pass the "
          f"likelihood-identity audit) — safe to submit")


if __name__ == "__main__":
    main()
