#!/usr/bin/env python
"""Decoder-free variants (treevae.nodec): z IS the likelihood's parameter vector.

Pins, for DM, DTM, LN, LTN and PLN, conditional (linear / film / mhattn u->z)
and unconditional:
  [1] the link is exactly the specified one (DM alpha = exp z; DTM a/(a+b) =
      sigmoid z with a+b = nu; LN logits = z; LTN psi = z; PLN log rate = z + c0)
  [2] no decoder parameter survives (trunk and head are parameter-free; DTM adds
      only its per-node log_nu, PLN only a fixed offset buffer)
  [3] the ELBO runs, backprops into the u prior and the u->z map, and
      generate()/reconstruct() return proper compositions
  [4] a state dict reloads exactly into a freshly converted model
  [5] options that read the decoder trunk are refused, and so is PLN-Tree
Run: python tests/test_nodec.py   (non-zero exit on failure)
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
warnings.filterwarnings("ignore")

import torch  # noqa: E402

from treevae.dm import FlatDMVAE, TreeDMVAE  # noqa: E402
from treevae.model import FlatVAE, TreeRatioVAE  # noqa: E402
from treevae.nodec import NU_INIT, decoder_free_dim, make_decoder_free  # noqa: E402
from treevae.pln import PLNVAE  # noqa: E402

FAIL = []


def check(name, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'}  {name}" + (f"   {detail}" if detail else ""))
    if not cond:
        FAIL.append(name)


K, NB = 12, 3
NN = K - 1


def toy_tree(k):
    left, parent = torch.zeros(k - 1, k), torch.zeros(k - 1, k)
    for i in range(k - 1):
        left[i, i] = 1.0
        parent[i, i:] = 1.0
    return left, parent


lm, pm = toy_tree(K)
POOL = dict(batch_depth_pool=torch.full((NB, 8), 30000.0),
            batch_depth_pool_n=torch.full((NB,), 8, dtype=torch.long))
BASE = dict(K=K, n_batches=NB, hidden=16, n_layers=1, u_prior="learned_gaussian",
            zero_inflated=False)
TREE = dict(n_nodes=NN, left_mask=lm, parent_mask=pm)
FAMS = {   # model_type -> (class, kwargs, latent dim)
    "dm_flat": (FlatDMVAE, dict(BASE, count_depth=1000), K),
    "dm_tree": (TreeDMVAE, dict(BASE, count_depth=1000, **TREE), NN),
    "flat": (FlatVAE, dict(BASE, count_depth=1000, logit_explicit_effects=True,
                           logit_dist="legacy", logit_cov="lowrank"), K),
    "tree": (TreeRatioVAE, dict(BASE, count_depth=1000, psi_explicit_effects=True,
                                psi_dist="legacy", psi_cov="lowrank", psi_cov_effect=False,
                                **TREE), NN),
    "pln": (PLNVAE, dict(BASE, count_depth="n_reads", phi_cov="lowrank", **POOL), K),
}


def build(mtype, uz="linear", unconditional=False, **over):
    cls, kw, P = FAMS[mtype]
    kw = dict(kw, latent_dim=P, uz_type=uz, unconditional=unconditional, **over)
    torch.manual_seed(0)
    return make_decoder_free(cls(**kw), mtype)


counts = torch.distributions.Multinomial(1000, torch.ones(K) / K).sample((16,)).float()
s = torch.randint(0, NB, (16,))

print("[0] latent size comes from the bundle")
bundle = {"K": K, "n_nodes": NN}
check("dm_flat/flat/pln -> K, dm_tree/tree -> K-1",
      [decoder_free_dim(t, bundle) for t in ("dm_flat", "flat", "pln", "dm_tree", "tree")]
      == [K, K, K, NN, NN])

print("\n[1] the link is exactly the specified one")
z = torch.randn(5, K)
zt = torch.randn(5, NN)
m = build("dm_flat")
EPS = 1e-4   # dm._EPS, the conjugate heads' positivity floor
check("DM: alpha = exp(z) (+ floor)", torch.allclose(m.decode(z)[0], z.exp() + EPS, atol=1e-5))
m = build("dm_tree")
a, b, _ = m.decode(zt)
check("DTM: a/(a+b) = sigmoid(z)", torch.allclose(a / (a + b), torch.sigmoid(zt), atol=1e-5))
check("DTM: a+b = nu (starts at NU_INIT)", torch.allclose(a + b, torch.full_like(a, NU_INIT + 2 * EPS), atol=1e-4))
m = build("flat")
check("LN: logits = z", torch.equal(m.decode(z)[0], z))
eps = torch.randn(5, K)
check("LN: logits = z + eps", torch.allclose(m.decode(z, eps=eps)[0], z + eps))
m = build("tree")
check("LTN: psi = z", torch.equal(m.decode(zt)[0], zt))
m = build("pln")
c0 = float(m.dec_phi.offset[0])
check("PLN: log rate = z + c0 (fixed)", torch.allclose(m.decode(z)[0], z + c0)
      and not any("dec_phi" in n for n, _ in m.named_parameters()))

print("\n[2] no decoder parameter survives")
for mtype in FAMS:
    m = build(mtype)
    dec = [n for n, _ in m.named_parameters() if n.startswith("dec")]
    allowed = {"dm_tree": []}.get(mtype, [])
    check(f"{mtype}: trunk is the identity and the head has no parameters",
          isinstance(m.dec, torch.nn.Identity) and dec == allowed, str(dec))
check("dm_tree: exactly one extra tensor, log_nu (K-1)",
      tuple(build("dm_tree").log_nu.shape) == (NN,))

print("\n[3] ELBO, gradients, generation, reconstruction")
for mtype in FAMS:
    for uz, uncond in (("linear", False), ("film", False), ("mhattn", False), ("linear", True)):
        tag = "unconditional" if uncond else uz
        try:
            m = build(mtype, uz=uz, unconditional=uncond)
            loss, d = m.elbo(counts, s)
            loss.backward()
            # one-component prior: its mixture logits are constant by construction
            prior_g = all(p.grad is not None and p.grad.abs().sum() > 0
                          for n, p in m.u_prior.named_parameters() if n != "logits")
            uz_g = uncond or any(p.grad is not None and p.grad.abs().sum() > 0
                                 for p in m.uz.parameters())
            with torch.no_grad():
                props = m.generate(1, 7)
                props = props[0] if isinstance(props, tuple) else props
                rec = m.reconstruct(counts, s)
                rec = rec[0] if isinstance(rec, tuple) else rec
            ok = (torch.isfinite(loss) and prior_g and uz_g
                  and torch.allclose(props.sum(-1), torch.ones(7), atol=1e-4)
                  and torch.allclose(rec.sum(-1), torch.ones(len(counts)), atol=1e-4))
            check(f"{mtype}/{tag}: finite loss, prior + u->z get gradient, proper outputs", ok,
                  f"loss {float(loss):.1f}")
        except Exception as e:   # noqa: BLE001 -- report and keep going
            check(f"{mtype}/{tag}", False, f"{type(e).__name__}: {e}")

print("\n[4] a state dict reloads exactly into a freshly converted model")
for mtype in FAMS:
    a = build(mtype, uz="mhattn")
    with torch.no_grad():
        for p in a.parameters():
            p.add_(0.01 * torch.randn_like(p))
    b = build(mtype, uz="mhattn")
    b.load_state_dict(a.state_dict(), strict=True)
    zz = torch.randn(4, FAMS[mtype][2])
    same = all(torch.equal(x, y) for x, y in zip(a.decode(zz), b.decode(zz)) if torch.is_tensor(x))
    check(f"{mtype}: strict reload, identical decode", same)

print("\n[5] refusals")
for name, over, mtype in (("zero_inflated", dict(zero_inflated=True), "flat"),
                          ("psi_hetero", dict(psi_hetero=True), "tree"),
                          ("poisson_depth", dict(poisson_depth=True, count_depth="n_reads", **POOL), "tree")):
    try:
        build(mtype, **over); ok = False
    except (ValueError, TypeError):
        ok = True
    check(f"refuses {name}", ok)
try:
    decoder_free_dim("pln_tree", bundle); ok = False
except ValueError:
    ok = True
check("refuses pln_tree", ok)

print("\n[6] deterministic decoder: *_cov='none' makes eps identically zero")
DET = {"flat": (FlatVAE, dict(FAMS["flat"][1], logit_cov="none"), "logit_residual", K),
       "tree": (TreeRatioVAE, dict(FAMS["tree"][1], psi_cov="none"), "psi_residual", NN),
       "pln": (PLNVAE, dict(FAMS["pln"][1], phi_cov="none"), "phi_residual", K)}
for mtype, (cls, kw, attr, P) in DET.items():
    torch.manual_seed(0)
    m = cls(**dict(kw, latent_dim=4, uz_type="film"))
    res = getattr(m, attr)
    no_params = sum(p.numel() for p in res.parameters()) == 0
    loss, d = m.elbo(counts, s)
    loss.backward()
    zz = torch.randn(6, 4)
    with torch.no_grad():
        p1 = m._gated_props(zz, torch.zeros(6, dtype=torch.long), True)
        p2 = m._gated_props(zz, torch.zeros(6, dtype=torch.long), True)
        mu, lv = res.posterior(torch.randn(3, 16))
    check(f"{mtype}: zero residual (no params, eps=0, KL=0), composition deterministic given z",
          no_params and torch.equal(p1, p2) and torch.isfinite(loss)
          and torch.equal(res.sample(mu, lv), torch.zeros_like(mu))
          and float(res.kl(mu, lv)) == 0.0)

print("\n[7] direct compositions: generated 'counts' are props * depth, no sampling")
for mtype, (cls, kw, attr, P) in DET.items():
    torch.manual_seed(0)
    m = cls(**dict(kw, latent_dim=4, uz_type="film"))
    with torch.no_grad():
        torch.manual_seed(5); p_s, c_s = m.generate(1, 6, return_counts=True)
        m.direct_compositions = True
        torch.manual_seed(5); p_d, c_d = m.generate(1, 6, return_counts=True)
        rep = m.reconstruct_predictive(counts, s, n_rep=2)
    exact = torch.allclose(c_d / c_d.sum(-1, keepdim=True), p_d, atol=1e-6)
    sampled_is_integer = torch.equal(c_s, c_s.round())
    nonint = not torch.equal(c_d, c_d.round())
    check(f"{mtype}: direct counts/sum == props exactly; default stays a count draw",
          exact and sampled_is_integer and nonint and torch.isfinite(rep).all(),
          f"richness direct {float((c_d > 0).sum(-1).float().mean()):.1f} of {K}")

print("\nFAILED: " + ", ".join(FAIL) if FAIL else "\nALL PASS")
sys.exit(1 if FAIL else 0)
