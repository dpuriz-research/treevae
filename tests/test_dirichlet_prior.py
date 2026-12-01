"""The Dirichlet latent arms: u on the simplex with a Dirichlet q and prior.

``u_prior="dirichlet"`` fixes the prior concentration at one (uniform on the
simplex, the analogue of N(0, I)) and ``"learned_dirichlet"`` fits it. Unlike
the learned-Gaussian arms these replace the LATENT, not only its density, so
what is checked here is that the substitution reaches every path that consumes
u -- the ELBO draw, the KL, prior generation, point reconstruction and the
posterior predictive -- in every family, and that the Gaussian default is
untouched.

Plain script: non-zero exit on failure.
"""
import sys
import traceback

sys.path.insert(0, "src")

import torch

from treevae.dm import FlatDMVAE, TreeDMVAE
from treevae.model import DIRICHLET_U_PRIORS, FlatVAE, TreeRatioVAE
from treevae.pln import PLNTreeVAE, PLNVAE

torch.manual_seed(0)
K, NB, B, DEPTH, L = 8, 3, 16, 500, 4


def toy_tree(k):
    left = torch.zeros(k - 1, k)
    parent = torch.zeros(k - 1, k)
    for i in range(k - 1):
        left[i, i] = 1.0
        parent[i, i:] = 1.0
    return left, parent


LEFT, PARENT = toy_tree(K)
TREE = dict(n_nodes=K - 1, left_mask=LEFT, parent_mask=PARENT)
BASE = dict(K=K, n_batches=NB, latent_dim=L, hidden=16, n_layers=1,
            count_depth=DEPTH)
props = torch.distributions.Dirichlet(torch.ones(K)).sample((B,))
COUNTS = torch.distributions.Multinomial(DEPTH, probs=props).sample()
S = torch.randint(0, NB, (B,))

FAMILIES = [
    ("tree", TreeRatioVAE, dict(BASE, **TREE)),
    ("flat", FlatVAE, dict(BASE)),
    ("dm_tree", TreeDMVAE, dict(BASE, **TREE)),
    ("dm_flat", FlatDMVAE, dict(BASE)),
    ("pln", PLNVAE, dict(BASE)),
    ("pln_tree", PLNTreeVAE, dict(BASE, **TREE)),
]

failures = []


def check(name, fn):
    try:
        fn()
        print(f"  ok   {name}")
    except Exception:
        failures.append(name)
        print(f"  FAIL {name}")
        traceback.print_exc()


# [1] every family trains, generates and reconstructs under both arms ─────────
print("[1] end-to-end, both arms x six families")
for u_prior in DIRICHLET_U_PRIORS:
    for tag, cls, kw in FAMILIES:
        def case(cls=cls, kw=kw, u_prior=u_prior):
            torch.manual_seed(0)
            m = cls(**kw, u_prior=u_prior)
            out = m.elbo(COUNTS, S, n_train=B)
            loss = out[0] if isinstance(out, tuple) else out
            loss.backward()
            assert torch.isfinite(loss), "non-finite loss"
            grads = [p.grad for p in m.u_dirichlet.parameters()
                     if p.requires_grad]
            assert grads and all(g is not None and torch.isfinite(g).all()
                                 for g in grads), "no finite latent gradient"
            with torch.no_grad():
                gen = m.generate(1, 8)
                rec = m.reconstruct(COUNTS, S)
                pred = m.reconstruct_predictive(COUNTS, S, n_rep=3)
            for label, x in (("generate", gen), ("reconstruct", rec)):
                x = x[0] if isinstance(x, tuple) else x
                assert torch.isfinite(x).all(), f"{label} not finite"
            assert pred.shape[0] == 3, "predictive lost its replicate axis"
        check(f"{tag} x {u_prior}", case)

# [2] u is genuinely on the simplex ───────────────────────────────────────────
print("[2] the drawn latent lies on the simplex")


def simplex():
    m = TreeRatioVAE(**dict(BASE, **TREE), u_prior="dirichlet")
    h = m._enc_hidden(COUNTS, S)
    mean, logvar, alpha = m._posterior(h)
    u = m._reparam_q(mean, logvar, alpha)
    assert (u >= 0).all(), "negative coordinate"
    assert torch.allclose(u.sum(-1), torch.ones(B), atol=1e-5), "does not sum to 1"
    assert torch.allclose(mean.sum(-1), torch.ones(B), atol=1e-5), \
        "posterior mean off the simplex"
    prior = m.sample_u_prior(64, torch.device("cpu"))
    assert torch.allclose(prior.sum(-1), torch.ones(64), atol=1e-5), \
        "prior draw off the simplex"
    assert u.requires_grad, "rsample is not reparameterised"


check("simplex support (q, mean, prior)", simplex)

# [3] the KL is the analytic Dirichlet-Dirichlet KL ───────────────────────────
print("[3] KL against torch.distributions")


def kl_matches():
    for u_prior in DIRICHLET_U_PRIORS:
        m = FlatVAE(**BASE, u_prior=u_prior)
        h = m._enc_hidden(COUNTS, S)
        _, _, alpha = m._posterior(h)
        got = m._u_prior_kl(None, None, None, alpha)
        a0 = m.u_dirichlet.prior_concentration()
        want = torch.distributions.kl_divergence(
            torch.distributions.Dirichlet(alpha),
            torch.distributions.Dirichlet(a0.expand_as(alpha))).mean()
        assert torch.allclose(got, want, atol=1e-6), f"{u_prior}: {got} vs {want}"
        assert got >= -1e-6, "negative KL"


check("kl_divergence agreement", kl_matches)

# [4] the two arms differ in the right way ────────────────────────────────────
print("[4] isotropic is fixed at one; learned is trainable")


def arms_differ():
    iso = FlatVAE(**BASE, u_prior="dirichlet")
    assert torch.allclose(iso.u_dirichlet.prior_concentration(), torch.ones(L)), \
        "isotropic prior is not Dir(1,...,1)"
    assert not any(n.endswith("log_alpha0")
                   for n, _ in iso.u_dirichlet.named_parameters()), \
        "isotropic arm has a trainable prior"
    lrn = FlatVAE(**BASE, u_prior="learned_dirichlet")
    assert torch.allclose(lrn.u_dirichlet.prior_concentration(), torch.ones(L)), \
        "learned arm should START at Dir(1,...,1)"
    loss = lrn.elbo(COUNTS, S, n_train=B)
    (loss[0] if isinstance(loss, tuple) else loss).backward()
    g = lrn.u_dirichlet.log_alpha0.grad
    assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0, \
        "learned prior concentration receives no gradient"
    # and it actually moves under optimisation
    before = lrn.u_dirichlet.prior_concentration().detach().clone()
    opt = torch.optim.Adam(lrn.parameters(), lr=5e-2)
    for _ in range(20):
        opt.zero_grad()
        out = lrn.elbo(COUNTS, S, n_train=B)
        (out[0] if isinstance(out, tuple) else out).backward()
        opt.step()
    after = lrn.u_dirichlet.prior_concentration().detach()
    assert not torch.allclose(before, after, atol=1e-4), \
        "learned concentration did not move in 20 steps"


check("arm semantics", arms_differ)

# [5] the Gaussian default is untouched ───────────────────────────────────────
print("[5] the Gaussian path is unchanged")


def gaussian_untouched():
    m = TreeRatioVAE(**dict(BASE, **TREE))
    assert m.u_dirichlet is None, "default model built a Dirichlet latent"
    assert not any("u_dirichlet" in k for k in m.state_dict()), \
        "default state dict gained Dirichlet weights"
    torch.manual_seed(1)
    a = m.elbo(COUNTS, S, n_train=B)
    torch.manual_seed(1)
    b = m.elbo(COUNTS, S, n_train=B)
    a = a[0] if isinstance(a, tuple) else a
    b = b[0] if isinstance(b, tuple) else b
    assert torch.allclose(a, b), "the Gaussian path stopped being deterministic"
    # the Gaussian mean head is what a standard model reconstructs from
    h = m._enc_hidden(COUNTS, S)
    assert torch.allclose(m._posterior_mean(h), m.enc_mu(h)), \
        "_posterior_mean diverged from enc_mu on a Gaussian model"


check("gaussian default", gaussian_untouched)

# [6] incompatible combinations are refused, not silently ignored ─────────────
print("[6] guards")


def guards():
    try:
        TreeDMVAE(**dict(BASE, **TREE), u_prior="dirichlet", enc_cov="lowrank")
    except ValueError:
        pass
    else:
        raise AssertionError("enc_cov + dirichlet was accepted")
    # free_bits: DM/DTM/PLN assign self.free_bits after super().__init__(), so
    # the constructor guard reads 0.0 there and the refusal has to come from the
    # KL hook instead. It must fire at the first step, not train silently.
    m = TreeDMVAE(**dict(BASE, **TREE), u_prior="dirichlet", free_bits=0.25)
    try:
        m.elbo(COUNTS, S, n_train=B)
    except ValueError:
        pass
    else:
        raise AssertionError("free_bits + dirichlet trained without complaint")
    from treevae.vamp_prior import with_vamp_prior
    try:
        with_vamp_prior(FlatVAE)(**BASE, u_prior="dirichlet",
                                 pseudo_init=torch.randn(4, K))
    except ValueError:
        pass
    else:
        raise AssertionError("VampPrior wrapped a Dirichlet latent")


check("refusals", guards)

# [7] a trained checkpoint reloads ────────────────────────────────────────────
print("[7] state-dict round trip")


def reload_roundtrip():
    for u_prior in DIRICHLET_U_PRIORS:
        src = FlatVAE(**BASE, u_prior=u_prior)
        out = src.elbo(COUNTS, S, n_train=B)      # train a step so weights move
        (out[0] if isinstance(out, tuple) else out).backward()
        with torch.no_grad():
            for p in src.parameters():
                if p.grad is not None:
                    p -= 0.01 * p.grad
        sd = src.state_dict()
        assert any("u_dirichlet" in k for k in sd), "latent missing from state dict"
        dst = FlatVAE(**BASE, u_prior=u_prior)
        # strict: build_model raises on any mismatch, which is how a silently
        # renamed or dropped buffer has been caught here before.
        dst.load_state_dict(sd, strict=True)
        h = dst._enc_hidden(COUNTS, S)
        assert torch.allclose(dst.u_dirichlet.concentration(h),
                              src.u_dirichlet.concentration(h)), \
            "reloaded posterior differs"
        assert torch.allclose(dst.u_dirichlet.prior_concentration(),
                              src.u_dirichlet.prior_concentration()), \
            "reloaded prior concentration differs"
    # a Gaussian checkpoint must NOT load into a Dirichlet model, and vice versa
    g = FlatVAE(**BASE)
    d = FlatVAE(**BASE, u_prior="dirichlet")
    for a, b, what in ((g, d, "gaussian -> dirichlet"),
                       (d, g, "dirichlet -> gaussian")):
        try:
            b.load_state_dict(a.state_dict(), strict=True)
        except RuntimeError:
            continue
        raise AssertionError(f"{what} loaded silently")


check("reload", reload_roundtrip)

# [8] the Dirichlet VampPrior is a live mixture of Dirichlet posteriors ───────
print("[8] Dirichlet VampPrior")


def dirichlet_vamp():
    from treevae.vamp_prior import with_dirichlet_vamp_prior

    for tag, cls, kw in FAMILIES:
        wrapped = with_dirichlet_vamp_prior(cls)
        torch.manual_seed(0)
        m = wrapped(**kw, u_prior="dirichlet", n_pseudo=8,
                    pseudo_counts=COUNTS)
        out = m.elbo(COUNTS, S, n_train=B)
        loss, diag = out
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(diag["kl"]), \
            f"{tag}: non-finite objective"
        # alpha_head is deliberately zero-initialised, so all pseudo-
        # posteriors are identical on the first step and the pseudo-input
        # gradient is correctly zero. Reconstruction moves alpha_head; from
        # the next step onward the learned pseudo-inputs must be live.
        opt = torch.optim.SGD(m.parameters(), lr=1e-3)
        opt.step(); opt.zero_grad()
        loss2, _ = m.elbo(COUNTS, S, n_train=B)
        loss2.backward()
        assert m.vamp.pseudo.grad is not None \
            and torch.isfinite(m.vamp.pseudo.grad).all() \
            and m.vamp.pseudo.grad.abs().sum() > 0, \
            f"{tag}: pseudo-inputs receive no finite gradient"
        with torch.no_grad():
            u = m.sample_u_prior(32, torch.device("cpu"))
            p = m.generate(0, 8)
            pv, pc = m.generate(0, 8, mode="vamp", vamp_counts=COUNTS,
                                vamp_s=S, return_counts=True)
        assert u.shape == (32, L) and (u >= 0).all(), f"{tag}: bad prior draw"
        assert torch.allclose(u.sum(-1), torch.ones(32), atol=1e-5), \
            f"{tag}: prior draw is off simplex"
        assert p.shape == pv.shape == pc.shape == (8, K), \
            f"{tag}: generation path shape mismatch"

        # Strict round trip: pseudo-inputs and the Dirichlet posterior head are
        # both part of the checkpoint and must reproduce a seeded prior draw.
        m2 = wrapped(**kw, u_prior="dirichlet", n_pseudo=8,
                     pseudo_counts=COUNTS)
        m2.load_state_dict(m.state_dict(), strict=True)
        torch.manual_seed(91); a = m.generate(1, 8)
        torch.manual_seed(91); b = m2.generate(1, 8)
        assert torch.allclose(a, b, atol=1e-6), f"{tag}: reload changed draws"

    # The public config route must select the new wrapper rather than silently
    # normalising to the fixed Dirichlet prior.
    from treevae import loader

    class DS:
        pass

    ds = DS(); ds.counts = COUNTS; ds.b_n = S
    pool = torch.full((NB, B), float(DEPTH))
    bundle = dict(
        K=K, n_batches=NB, n_nodes=K - 1, left_mask=LEFT,
        parent_mask=PARENT, dataset=ds, b_n=S, n_subjects=B,
        batch_taxon_present=torch.ones(NB, K),
        batch_taxon_prev=torch.ones(NB, K),
        batch_depth_pool=pool,
        batch_depth_pool_n=torch.full((NB,), B, dtype=torch.long),
    )
    cfg = dict(latent_dim=L, hidden=16, n_layers=1, count_depth=DEPTH,
               u_prior="vamp_dirichlet", n_pseudo=8, free_bits=0.0,
               seed=0, zero_inflated=False, loss_mode="elbo")
    routed = loader.build_vae("flat", cfg, bundle, n_subjects=B)
    assert type(routed).__name__.startswith("DirichletVamp"), \
        "loader did not construct the Dirichlet VampPrior wrapper"
    assert routed.u_dirichlet is not None and hasattr(routed, "vamp")


check("mixture objective, generation, reload, and config route", dirichlet_vamp)

print()
if failures:
    print(f"FAILED: {len(failures)} case(s): {failures}")
    sys.exit(1)
print("all Dirichlet-latent checks passed")
