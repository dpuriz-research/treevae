#!/usr/bin/env python
"""The u-prior contract: it must reach EVERY likelihood family, not just LTN.

WHY THIS EXISTS. Until 2026-09-12 the fitted u prior was built in
``TreeRatioVAE.__init__`` and forwarded by ``loader.model_extras`` only for
``model_type == "tree"``. A config that asked for ``u_prior="learned_mog"`` on
LN, DM, DTM, PLN or PLN-Tree therefore had the key SILENTLY DROPPED: the run
trained against a plain N(0, I) while its name, its config and its write-up all
said otherwise. Section 3.3.3 (Choice of Prior) compares priors ACROSS
likelihoods, so five of its six families would have been a no-op arm.

The same failure mode has now hit this repo three times (``psi_cov`` inert under
psi_dist="dirichlet"; ``phi_hetero`` never existing at all; this). The defence is
always the same and is what the tests below assert: an option that is accepted
must be shown to MOVE something.

Run: python tests/test_u_prior.py     (non-zero exit on failure)
"""
import sys, os, math, warnings
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
warnings.filterwarnings("ignore")

import torch
from treevae.model import TreeRatioVAE, FlatVAE
from treevae.dm import TreeDMVAE, FlatDMVAE
from treevae.pln import PLNVAE, PLNTreeVAE

FAIL = []
def check(name, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'}  {name}" + (f"   {detail}" if detail else ""))
    if not cond:
        FAIL.append(name)

K, NB, NN, L = 12, 3, 11, 4


def toy_tree(k):
    """A genuine rooted caterpillar tree (same helper tests/test_pln.py uses).

    PLN-Tree runs ``tree_levels`` over these masks and rejects anything that is
    not a single rooted tree, so the pair has to be a real topology rather than
    an arbitrary pattern of ones.
    """
    left, parent = torch.zeros(k - 1, k), torch.zeros(k - 1, k)
    for i in range(k - 1):
        left[i, i] = 1.0
        parent[i, i:] = 1.0
    return left, parent


lm, pm = toy_tree(K)
TK = dict(n_nodes=NN, left_mask=lm, parent_mask=pm, K=K, n_batches=NB,
          latent_dim=L, hidden=16, n_layers=1, count_depth=1000)
FK = dict(K=K, n_batches=NB, latent_dim=L, hidden=16, n_layers=1, count_depth=1000)
# The PLN family MODELS N, so it requires a real-depth cohort and the per-batch
# depth pool that goes with it (normally supplied by the bundle).
_POOL = dict(batch_depth_pool=torch.full((NB, 8), 30000.0),
             batch_depth_pool_n=torch.full((NB,), 8, dtype=torch.long))
PT = dict(n_nodes=NN, left_mask=lm, parent_mask=pm, K=K, n_batches=NB,
          latent_dim=L, hidden=16, n_layers=1, count_depth="n_reads", **_POOL)
PF = dict(K=K, n_batches=NB, latent_dim=L, hidden=16, n_layers=1,
          count_depth="n_reads", **_POOL)

#: every family that carries a u latent, i.e. every family section 3.3.3 spans.
FAMS = (("LTN", TreeRatioVAE, TK), ("LN", FlatVAE, FK),
        ("DTM", TreeDMVAE, TK), ("DM", FlatDMVAE, FK),
        ("PLN", PLNVAE, PF), ("PLN-Tree", PLNTreeVAE, PT))

counts = torch.distributions.Multinomial(1000, torch.ones(K) / K).sample((16,)).float()
s = torch.randint(0, NB, (16,))

print("[1] default is 'standard' -> no prior module, no extra state_dict keys")
for name, cls, kw in FAMS:
    torch.manual_seed(0); m = cls(**kw)
    extra = [k for k in m.state_dict() if k.startswith("u_prior")]
    check(f"{name}: u_prior is None and adds no parameters",
          m.u_prior is None and m.u_prior_type == "standard" and not extra)

print("\n[2] every family ACCEPTS a fitted prior (the old tree-only scoping)")
for name, cls, kw in FAMS:
    for kind, extra in (("learned_gaussian", {}),
                        ("learned_mog", {"u_prior_components": 5})):
        torch.manual_seed(0); m = cls(**kw, u_prior=kind, **extra)
        n_comp = 1 if kind == "learned_gaussian" else 5
        check(f"{name}/{kind}: built with {n_comp} component(s)",
              m.u_prior is not None and m.u_prior.n_components == n_comp)

print("\n[3] the prior is LIVE: it moves the KL and receives gradient")
for name, cls, kw in FAMS:
    torch.manual_seed(1); a = cls(**kw)
    torch.manual_seed(1); b = cls(**kw, u_prior="learned_mog", u_prior_components=5)
    torch.manual_seed(3); _, da = a.elbo(counts, s)
    torch.manual_seed(3); lb, db = b.elbo(counts, s)
    lb.backward()
    moved = abs(float(da["kl"]) - float(db["kl"])) > 1e-9
    grads = sum(1 for p in b.u_prior.parameters()
                if p.grad is not None and p.grad.abs().sum() > 0)
    check(f"{name}: kl moves and all 3 prior tensors get gradient",
          moved and grads == 3, f"kl {float(da['kl']):.4f} -> {float(db['kl']):.4f}")

print("\n[4] with no fitted prior the hook is BIT-IDENTICAL to the old _kl_u")
for name, cls, kw in FAMS:
    torch.manual_seed(1); m = cls(**kw)
    mu = torch.randn(8, L, requires_grad=True)
    lv = torch.randn(8, L) * 0.1
    u = torch.randn(8, L)
    same = all(torch.equal(m._u_prior_kl(mu, lv, u, None, fb),
                           m._kl_u(mu, lv, None, fb)) for fb in (0.0, 0.25))
    m._u_prior_kl(mu, lv, u, None, 0.0).backward()
    live = mu.grad is not None and mu.grad.abs().sum() > 0
    # A stray @torch.no_grad() on the hook would kill training silently; it did,
    # for about ten minutes, during the 2026-09-12 refactor.
    check(f"{name}: identical at free_bits 0/0.25 AND gradient survives",
          same and live)

print("\n[5] sample_u_prior and generate() both follow the fitted prior")
for name, cls, kw in FAMS:
    torch.manual_seed(0); m = cls(**kw, u_prior="learned_mog", u_prior_components=5)
    with torch.no_grad():
        before = float(m.sample_u_prior(4096, torch.device("cpu")).abs().mean())
        p0 = m.generate(0, 64)
        m.u_prior.loc.data += 25.0
        after = float(m.sample_u_prior(4096, torch.device("cpu")).abs().mean())
        p1 = m.generate(0, 64)
    shift = float((p0.mean(0) - p1.mean(0)).abs().max())
    check(f"{name}: draws track the prior and reach the composition",
          after > 20 > before and shift > 1e-4,
          f"|u| {before:.2f}->{after:.2f}, max dE[p] {shift:.5f}")

print("\n[6] free_bits is refused with a fitted prior (it floors a N(0,I) KL)")
for name, cls, kw in FAMS:
    if name == "LN":
        # FlatVAE takes no free_bits at all (and its elbo passes none), so the
        # combination is unreachable rather than refused. Assert that, so the
        # day someone adds the kwarg this test starts demanding the guard.
        import inspect
        check("LN: free_bits is not a FlatVAE argument at all",
              "free_bits" not in inspect.signature(cls.__init__).parameters)
        continue
    if name in ("DTM", "DM", "PLN", "PLN-Tree"):
        # these assign self.free_bits AFTER super().__init__(), so the
        # constructor check cannot see it -- loader.build_vae is the live guard
        # and is covered by [7]. Assert the ordering fact rather than a raise.
        torch.manual_seed(0); m = cls(**kw, free_bits=0.25)
        check(f"{name}: free_bits set post-init (loader guards it)",
              float(getattr(m, "free_bits", 0.0)) == 0.25)
        continue
    try:
        cls(**kw, u_prior="learned_mog", free_bits=0.25)
        check(f"{name}: free_bits + fitted prior raises", False)
    except ValueError:
        check(f"{name}: free_bits + fitted prior raises", True)

print("\n[7] loader.build_vae rejects the combination for EVERY family")
from treevae import loader
for mt in ("tree", "flat", "dm_tree", "dm_flat", "pln", "pln_tree"):
    try:
        loader.build_vae(mt, {"u_prior": "learned_mog", "free_bits": 0.25,
                              "latent_dim": L, "hidden": 16, "n_layers": 1,
                              "count_depth": 1000}, {}, n_subjects=0)
        check(f"{mt}: loader rejects prior+free_bits", False)
    except ValueError as e:
        check(f"{mt}: loader rejects prior+free_bits",
              "free_bits" in str(e) and "u_prior" in str(e))
    except Exception as e:
        check(f"{mt}: loader rejects prior+free_bits (got {type(e).__name__})", False)

print("\n[8] an unknown u_prior is REFUSED, never silently ignored")
for name, cls, kw in FAMS:
    try:
        cls(**kw, u_prior="definitely_not_a_prior")
        check(f"{name}: unknown prior raises", False)
    except ValueError:
        check(f"{name}: unknown prior raises", True)

print("\n[9] VampPrior is reachable from a CONFIG and survives a reload")
# Until 2026-09-12 vamp_prior.py was fully implemented but wired to nothing:
# its own docstring said "Not wired into loader.build_vae; construct it
# directly". Section 3.3.3's whole point is the prior, and VampPrior is the
# canonical alternative to N(0, I), so a config has to be able to ask for it.
from treevae.tree import sample_counts
_B = 240
_depth = torch.randint(20_000, 60_000, (_B,)).float()
_s = torch.arange(_B) % NB
_props = torch.distributions.Dirichlet(torch.ones(K)).sample((_B,))
_counts = sample_counts(_props, depth=_depth)
_pool = torch.zeros(NB, _B); _pool_n = torch.zeros(NB, dtype=torch.long)
for _b in range(NB):
    _d = _depth[_s == _b]; _pool[_b, :len(_d)] = _d; _pool_n[_b] = len(_d)


class _DS:
    pass


_ds = _DS(); _ds.counts = _counts
BUNDLE = dict(K=K, n_batches=NB, n_nodes=K - 1, left_mask=lm, parent_mask=pm,
              dataset=_ds, batch_taxon_present=(torch.rand(NB, K) > 0.2).float(),
              batch_taxon_prev=torch.rand(NB, K).clamp(.05, .95),
              batch_depth_pool=_pool, batch_depth_pool_n=_pool_n, n_subjects=_B)
CFG = dict(latent_dim=L, hidden=16, n_layers=1, seed=0, zero_inflated=False,
           uz_type="xattn1", loss_mode="elbo", count_depth="n_reads",
           free_bits=0.0)

for mt in ("tree", "flat", "dm_tree", "dm_flat", "pln", "pln_tree"):
    cfg = dict(CFG, u_prior="vamp", n_pseudo=32)
    torch.manual_seed(0)
    m = loader.build_vae(mt, cfg, BUNDLE, n_subjects=_B)
    # the pseudo-inputs must live in the space the ENCODER reads, which differs
    # per family (node log-odds vs CLR) -- a mismatch here would put the mixture
    # somewhere the encoder never maps data to.
    want = m._feature(_counts[:2]).shape[1]
    ok_dim = hasattr(m, "vamp") and m.vamp.pseudo.shape == (32, want)
    lo, _dg = m.elbo(_counts[:32], _s[:32])
    lo.backward()
    g = m.vamp.pseudo.grad
    check(f"{mt}: vamp built in feature space and trains",
          ok_dim and g is not None and g.abs().sum() > 0)
    ck = dict(config=cfg, model_type=mt, state_dict=m.state_dict(), n_subjects=_B)
    m2 = loader.build_model(ck, BUNDLE, device=torch.device("cpu"))
    torch.manual_seed(7); a = m.generate(0, 8)
    torch.manual_seed(7); b = m2.generate(0, 8)
    check(f"{mt}: vamp checkpoint reloads and regenerates identically",
          torch.allclose(a, b, atol=1e-6))

print("\n[10] vamp generate() accepts the SCORER's exact call signature")
# score_one._generate_matched passes vamp_counts=/vamp_s= on EVERY call,
# including mode="prior". Section [9] above called generate(0, 8) and passed,
# so it did NOT catch this: 11 of 13 vamp cells then failed h^2 scoring with
# "_gated_props() got an unexpected keyword argument 'vamp_counts'" AFTER a
# full training sweep. Exercise the real call shape, not a convenient one.
for mt in ("tree", "flat", "dm_tree", "dm_flat", "pln", "pln_tree"):
    torch.manual_seed(0)
    m = loader.build_vae(mt, dict(CFG, u_prior="vamp", n_pseudo=32),
                         BUNDLE, n_subjects=_B)
    try:
        out = m.generate(0, 8, mode="prior", vamp_counts=None, vamp_s=None,
                         return_counts=True, apply_gate=True)
        ok = isinstance(out, tuple) and out[0].shape == (8, K)
    except TypeError as e:
        ok = False
        print(f"        {type(e).__name__}: {e}")
    check(f"{mt}: generate(mode='prior', vamp_counts=..., return_counts=True)", ok)

# and the vamp-generation path itself must still reach the parent
for mt in ("tree", "flat"):
    torch.manual_seed(0)
    m = loader.build_vae(mt, dict(CFG, u_prior="vamp", n_pseudo=32),
                         BUNDLE, n_subjects=_B)
    try:
        out = m.generate(0, 8, mode="vamp", vamp_counts=_counts[:16],
                         vamp_s=_s[:16], return_counts=True, apply_gate=True)
        ok = isinstance(out, tuple) and out[0].shape == (8, K)
    except Exception as e:
        ok = False
        print(f"        {type(e).__name__}: {e}")
    check(f"{mt}: mode='vamp' still delegates to the parent", ok)

print("\n[11] vamp generation honours the tail temperature")
# vamp_prior.generate() had its own _gated_props call that skipped _tail(),
# so a vamp run silently generated at T=1 whatever the config said -- and the
# tail temperature is the only intervention measured to move LTN's richness.
for mt in ("tree", "flat"):
    torch.manual_seed(0)
    m = loader.build_vae(mt, dict(CFG, u_prior="vamp", n_pseudo=32),
                         BUNDLE, n_subjects=_B)
    with torch.no_grad():
        torch.manual_seed(5); p_hot = m.generate(0, 64)
        # cutoff 0.05, not the production 1e-3: at K=12 the mean proportion is
        # 0.083 and LN's smallest generated value is ~2e-3, so a 1e-3 cutoff
        # leaves the tail EMPTY and the temperature is correctly a no-op. That
        # would make this test pass or fail on cohort size rather than on
        # whether the plumbing works.
        m.set_tail_temperature(0.25, 0.05)
        torch.manual_seed(5); p_cold = m.generate(0, 64)
    assert float((p_hot < 0.05).float().mean()) > 0, f"{mt}: empty tail, test void"
    check(f"{mt}: set_tail_temperature reaches vamp generation",
          float((p_hot - p_cold).abs().max()) > 1e-6)

print()
if FAIL:
    print(f"FAILED ({len(FAIL)}): " + "; ".join(FAIL)); sys.exit(1)
print("all u-prior checks passed")
