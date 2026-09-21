"""Synthetic end-to-end smoke tests for every active model family.

The active boundary is TreeRatioVAE/LTN, FlatVAE/LN, TreeDMVAE/DTM, FlatDMVAE/DM,
their explicit-covariance variants, and MB-GAN. Retired comparison models are
kept under ``archive/legacy_20260823_model_prune`` with their original tests.
"""
import sys
import traceback

sys.path.insert(0, "src")

import torch

from treevae.dm import TreeDMVAE, FlatDMVAE
from treevae.ltn_cov import LNCovVAE, LTNCovVAE
from treevae.mbgan import MBGAN
from treevae.model import FlatVAE, TreeRatioVAE


torch.manual_seed(0)
K, NB, B, DEPTH = 8, 3, 16, 500


def toy_tree(k):
    """Caterpillar tree masks with k-1 internal nodes."""
    left = torch.zeros(k - 1, k)
    parent = torch.zeros(k - 1, k)
    for i in range(k - 1):
        left[i, i] = 1.0
        parent[i, i:] = 1.0
    return left, parent


LEFT, PARENT = toy_tree(K)
TREE = dict(n_nodes=K - 1, left_mask=LEFT, parent_mask=PARENT)
BASE = dict(K=K, n_batches=NB, latent_dim=4, hidden=16, n_layers=1,
            count_depth=DEPTH)

props = torch.distributions.Dirichlet(torch.ones(K)).sample((B,))
counts = torch.distributions.Multinomial(DEPTH, probs=props).sample()
s = torch.randint(0, NB, (B,))
subj = torch.arange(B)
batch_taxon_present = (torch.rand(NB, K) > 0.2).float()
batch_taxon_prev = torch.rand(NB, K).clamp(0.05, 0.95)


def common(**overrides):
    out = dict(BASE, batch_taxon_present=batch_taxon_present,
               batch_taxon_prev=batch_taxon_prev)
    out.update(overrides)
    return out


CASES = []
for loss_mode in ("elbo", "elbo_mrvi"):
    for unconditional in (False, True):
        for zi_mode in ("per_sample", "batch_wide", "batch_binom"):
            kw = common(loss_mode=loss_mode, unconditional=unconditional,
                        zero_inflated=True, zi_mode=zi_mode, uz_type="xattn1")
            CASES.extend([
                (f"ltn/{loss_mode}/unc={unconditional}/{zi_mode}",
                 lambda kw=kw: TreeRatioVAE(**TREE, **kw)),
                (f"ln/{loss_mode}/unc={unconditional}/{zi_mode}",
                 lambda kw=kw: FlatVAE(**kw)),
                (f"dtm/{loss_mode}/unc={unconditional}/{zi_mode}",
                 lambda kw=kw: TreeDMVAE(**TREE, **kw)),
                (f"dm/{loss_mode}/unc={unconditional}/{zi_mode}",
                 lambda kw=kw: FlatDMVAE(**kw)),
            ])

# Repaired LTN support-mask likelihood: gate logits come from z and training
# exactly marginalises the same non-empty mask distribution used to generate.
CASES.append((
    "ltn/decoder_mask",
    lambda: TreeRatioVAE(
        **TREE,
        **common(unconditional=True, zero_inflated=True, zi_mode="per_sample",
                 zi_gate_source="decoder", zi_objective="masked_multinomial",
                 zi_max_states=65_536),
    ),
))

# Scalable decoder-conditioned learned gate used by the HMC-QC zoo.  Unlike the
# small-K exact-mask LTN case above, these retain the legacy presence objective;
# the point here is that every likelihood routes h_dec into the same gate head.
for name, make in (
    ("ltn", lambda kw: TreeRatioVAE(**TREE, **kw)),
    ("dtm", lambda kw: TreeDMVAE(**TREE, **kw)),
    ("dm", lambda kw: FlatDMVAE(**kw)),
    ("ln", lambda kw: FlatVAE(**kw)),
):
    CASES.append((
        f"{name}/decoder_gate_legacy",
        lambda make=make: make(common(
            zero_inflated=True, zi_mode="per_sample",
            zi_gate_source="decoder", zi_objective="legacy_presence")),
    ))

# Current stochastic LTN decoder and learned aggregate-prior ablations.
for prior in ("standard", "learned_gaussian", "learned_mog"):
    CASES.append((
        f"ltn/stochastic_psi/{prior}",
        lambda prior=prior: TreeRatioVAE(
            **TREE,
            **common(zero_inflated=False, psi_explicit_effects=True,
                     psi_hetero=True, psi_cov="lowrank", psi_noise_rank=2,
                     u_prior=prior, u_prior_components=3),
        ),
    ))

# psi_dist (TreeRatioVAE) / logit_dist (FlatVAE): the two-stage Gaussian and
# Dirichlet-hybrid output distributions, each with and without eps routed
# into the head that produces the distribution's parameters. "legacy"/the
# point-decoder default are already exercised throughout CASES above via
# common()'s implicit defaults, so this block only needs the NEW arms.
for psi_dist in ("gaussian", "dirichlet"):
    for eps_to_mlp in (False, True):
        CASES.append((
            f"ltn/psi_dist={psi_dist}/eps_to_mlp={eps_to_mlp}",
            lambda psi_dist=psi_dist, eps_to_mlp=eps_to_mlp: TreeRatioVAE(
                **TREE,
                **common(zero_inflated=False, psi_explicit_effects=True,
                         psi_dist=psi_dist, psi_eps_to_mlp=eps_to_mlp,
                         psi_noise_rank=2),
            ),
        ))
for logit_dist in ("gaussian", "dirichlet"):
    for eps_to_mlp in (False, True):
        CASES.append((
            f"ln/logit_dist={logit_dist}/eps_to_mlp={eps_to_mlp}",
            lambda logit_dist=logit_dist, eps_to_mlp=eps_to_mlp: FlatVAE(
                **common(zero_inflated=False, logit_explicit_effects=True,
                         logit_dist=logit_dist, logit_eps_to_mlp=eps_to_mlp,
                         logit_noise_rank=2),
            ),
        ))
# logit_hetero: FlatVAE's analog of psi_hetero (Sigma(z) for the eps latent
# itself, orthogonal to logit_dist).
CASES.append((
    "ln/logit_hetero",
    lambda: FlatVAE(**common(zero_inflated=False, logit_explicit_effects=True,
                             logit_hetero=True, logit_dist="gaussian")),
))

for loss_mode in ("elbo", "elbo_mrvi"):
    for covariance in ("diag", "glasso"):
        kw = common(loss_mode=loss_mode, zero_inflated=False, uz_type="mhattn",
                    uz_kwargs={"n_ctx": 4})
        CASES.extend([
            (f"ltn_cov/{covariance}/{loss_mode}",
             lambda kw=kw, covariance=covariance: LTNCovVAE(
                 **TREE, psi_cov=covariance, glasso_lambda=10.0, **kw)),
            (f"ln_cov/{covariance}/{loss_mode}",
             lambda kw=kw, covariance=covariance: LNCovVAE(
                 psi_cov=covariance, glasso_lambda=10.0, **kw)),
        ])

CASES.extend([
    ("ltn/mixed", lambda: TreeRatioVAE(
        **TREE, **common(sample_mode="mixed", n_subjects=B))),
    ("dtm/moe", lambda: TreeDMVAE(
        **TREE, **common(sample_mode="moe"))),
    ("ln/encoder_unconditioned", lambda: FlatVAE(
        **common(enc_cond="none"))),
])

# Matched stochastic latent batch random effect: q(r|x,u,b) is exercised in
# elbo/reconstruction and p(r|u,b) in generation for every active likelihood.
BRE = dict(latent_batch_re_mode="amortized", latent_batch_re_hidden=12,
           latent_batch_re_layers=1, latent_batch_re_conditioner="mlp")
CASES.extend([
    ("ltn/amortized_batch_re", lambda: TreeRatioVAE(**TREE, **common(**BRE))),
    ("dtm/amortized_batch_re", lambda: TreeDMVAE(**TREE, **common(**BRE))),
    ("dm/amortized_batch_re", lambda: FlatDMVAE(**common(**BRE))),
    ("ln/amortized_batch_re", lambda: FlatVAE(**common(**BRE))),
    ("ltn_cov/amortized_batch_re", lambda: LTNCovVAE(
        **TREE, psi_cov="diag", **common(zero_inflated=False, **BRE))),
    ("ln_cov/amortized_batch_re", lambda: LNCovVAE(
        psi_cov="diag", **common(zero_inflated=False, **BRE))),
])

# ABACO-style adversarial batch-invariance penalty on u (u_adv_weight, off by
# default). One representative per family; the GRL mechanism itself (forward
# identity, backward negated, discriminator's own grad unreversed) has its own
# dedicated unit checks -- these confirm it plugs into elbo()/diag_dict()
# cleanly for every family that shares _CovVAEBase.
UADV = dict(u_adv_weight=1.0, u_adv_hidden=8, u_adv_grl_lambda=1.0)
CASES.extend([
    ("ltn/u_adv", lambda: TreeRatioVAE(**TREE, **common(**UADV))),
    ("ln/u_adv", lambda: FlatVAE(**common(**UADV))),
    ("dtm/u_adv", lambda: TreeDMVAE(**TREE, **common(**UADV))),
    ("dm/u_adv", lambda: FlatDMVAE(**common(**UADV))),
])


failures = []
for name, make in CASES:
    try:
        model = make()
        loss, diagnostics = model.elbo(counts, s, beta=1.0, n_train=B, subj=subj)
        loss.backward()
        assert torch.isfinite(loss), "non-finite loss"
        assert all(torch.isfinite(torch.as_tensor(value))
                   for value in diagnostics.values()), "non-finite diagnostic"
        with torch.no_grad():
            prior = model.generate(1, 5, mode="prior")
            assert prior.shape == (5, K)
            assert torch.allclose(prior.sum(1), torch.ones(5), atol=1e-4)
            vamp, vamp_counts = model.generate(
                0, 5, mode="vamp", vamp_counts=counts, vamp_s=s,
                return_counts=True,
            )
            assert vamp.shape == vamp_counts.shape == (5, K)
            assert model.generate(1, 5, mode="prior", cov_free=True).shape == (5, K)
            assert model.reconstruct(counts, s, cov_free=True).shape == (B, K)
            assert model.encode_u(counts, s).shape == (B, BASE["latent_dim"])
        print(f"  ok   {name}")
    except Exception as exc:  # keep running so one invocation reports every arm
        failures.append((name, exc))
        print(f"  FAIL {name}: {type(exc).__name__}: {exc}")
        traceback.print_exc()


for name, unconditional in (("mbgan", False), ("mbgan/unconditional", True)):
    try:
        model = MBGAN(K=K, n_batches=NB, unconditional=unconditional,
                      noise_dim=4, emb_dim=4, hidden=16, n_layers=1,
                      count_depth=DEPTH)
        critic_loss, _ = model.critic_loss(props, s)
        critic_loss.backward()
        model.generator_loss(s).backward()
        with torch.no_grad():
            generated = model.generate(1, 5)
            assert generated.shape == (5, K)
            assert torch.allclose(generated.sum(1), torch.ones(5), atol=1e-5)
            assert model.generate(1, 5, cov_free=True).shape == (5, K)
        print(f"  ok   {name}")
    except Exception as exc:
        failures.append((name, exc))
        print(f"  FAIL {name}: {type(exc).__name__}: {exc}")
        traceback.print_exc()


# count_depth="n_reads": real per-sample sequencing depth (cmd cohorts only,
# CLAUDE.md "Real sequencing depth (N_n)"). Synthetic per-batch pool with
# deliberately UNEQUAL sizes and a wide, batch-distinguishing depth range, so a
# bug that ignored batch_depth_pool_n (reading padding) or batch_id (wrong
# batch's pool) would show up as a shape error or as generated depths matching
# the wrong batch's range.
N_READS_POOL = torch.zeros(NB, B)
N_READS_POOL_N = torch.tensor([3, 5, 2][:NB])
for _b in range(NB):
    N_READS_POOL[_b, :N_READS_POOL_N[_b]] = torch.arange(1, N_READS_POOL_N[_b] + 1) * (10 ** (_b + 3))
NREADS_KW = dict(BASE, count_depth="n_reads", batch_taxon_present=batch_taxon_present,
                 batch_taxon_prev=batch_taxon_prev, batch_depth_pool=N_READS_POOL,
                 batch_depth_pool_n=N_READS_POOL_N, unconditional=False,
                 zero_inflated=False, loss_mode="elbo")
for name, make in (
    ("ltn/n_reads", lambda: TreeRatioVAE(**TREE, **NREADS_KW)),
    ("ln/n_reads", lambda: FlatVAE(**NREADS_KW)),
    ("dtm/n_reads", lambda: TreeDMVAE(**TREE, **NREADS_KW)),
    ("dm/n_reads", lambda: FlatDMVAE(**NREADS_KW)),
):
    try:
        model = make()
        loss, _ = model.elbo(counts, s, beta=1.0, n_train=B, subj=subj)
        loss.backward()
        with torch.no_grad():
            # generation bootstraps from the TARGET batch's pool -- never a
            # fixed value, and never another batch's range.
            _, gen_counts = model.generate(0, 200, mode="prior", return_counts=True)
            depths = gen_counts.sum(-1)
            assert depths.std() > 0, "generated depth is not heterogeneous"
            lo, hi = N_READS_POOL[0, :N_READS_POOL_N[0]].aminmax()
            assert depths.min() >= lo - 1 and depths.max() <= hi + 1, \
                f"generated depth {depths.min()}-{depths.max()} outside batch 0's real pool {lo}-{hi}"
            # reconstruction reuses the REAL input row's own depth exactly
            # (float32 rounding only -- see CLAUDE.md), not a pool draw.
            _, recon_counts = model.reconstruct(counts, s, return_counts=True)
            assert torch.allclose(recon_counts.sum(-1), counts.sum(-1), rtol=1e-3), \
                "reconstruction depth != the real input row's own depth"
        print(f"  ok   {name}")
    except Exception as exc:
        failures.append((name, exc))
        print(f"  FAIL {name}: {type(exc).__name__}: {exc}")
        traceback.print_exc()


try:
    expected = {
        TreeRatioVAE: True,
        FlatVAE: True,
        TreeDMVAE: True,
        FlatDMVAE: True,
        LTNCovVAE: True,
        LNCovVAE: True,
        MBGAN: False,
    }
    wrong = {cls.__name__: getattr(cls, "supports_vamp", None)
             for cls, value in expected.items()
             if getattr(cls, "supports_vamp", None) is not value}
    assert not wrong, f"wrong/missing supports_vamp: {wrong}"
    print("  ok   supports_vamp declarations")
except Exception as exc:
    failures.append(("supports_vamp", exc))
    traceback.print_exc()


print(f"\n{len(CASES) + 3 + 4} cases, {len(failures)} failures")
raise SystemExit(1 if failures else 0)
