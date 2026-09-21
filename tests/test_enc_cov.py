"""Encoder posterior covariance q(u | x, s): diag | lowrank | full.

The mean-field posterior every checkpoint so far was trained with is one of
three shapes now (``enc_cov``).  What has to hold:

  [1] both structured modes NEST "diag" exactly -- at a zero factor the KL and
      the draw are bit-identical to the diagonal ones, which is also the state
      the zero-initialised heads start training in.
  [2] the analytic KL matches torch.distributions.kl_divergence against an
      explicitly-materialised MultivariateNormal, for both shapes.
  [3] the reparameterised draw actually has covariance Sigma (checked against
      the same materialised Sigma by Monte Carlo).
  [4] the gradient reaches the factor head -- zero-init must be a warm start,
      not a fixed point (contrast HeteroLowRankCov, whose KL is degree >= 2 in
      L and WAS a fixed point at L=0; see CLAUDE.md's "Sigma(z)" section).
  [5] the combinations that would silently report a wrong KL are refused.

Plain script, non-zero exit on failure.
"""
import sys

sys.path.insert(0, "src")

import torch

from treevae.loader import build_vae
from treevae.model import ENC_COV_MODES

torch.manual_seed(0)
K, NB, B, L = 8, 3, 64, 6
FAILURES = []


def check(name, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  — {detail}" if detail else ""))
    if not cond:
        FAILURES.append(name)


def toy_tree(k):
    left, parent = torch.zeros(k - 1, k), torch.zeros(k - 1, k)
    for i in range(k - 1):
        left[i, i] = 1.0
        parent[i, i:] = 1.0
    return left, parent


LEFT, PARENT = toy_tree(K)
BUNDLE = dict(K=K, n_batches=NB, n_nodes=K - 1, left_mask=LEFT, parent_mask=PARENT,
              batch_taxon_present=(torch.rand(NB, K) > 0.2).float(),
              batch_taxon_prev=torch.rand(NB, K).clamp(0.05, 0.95), n_subjects=B)
BASE = dict(latent_dim=L, hidden=16, n_layers=1, seed=0, zero_inflated=False,
            uz_type="xattn1", loss_mode="elbo", count_depth=500)
props = torch.distributions.Dirichlet(torch.ones(K)).sample((B,))
counts = torch.distributions.Multinomial(500, probs=props).sample()
s = torch.randint(0, NB, (B,))
subj = torch.arange(B)


def sigma_of(model, mu, logvar, factor):
    """Materialise Sigma explicitly, straight from the definition in the docs."""
    var = torch.diag_embed(logvar.exp())
    if factor is None or model.enc_cov == "diag":
        return var
    if model.enc_cov == "lowrank":
        return factor @ factor.transpose(-2, -1) + var
    C = factor + torch.diag_embed(torch.exp(0.5 * logvar))
    return C @ C.transpose(-2, -1)


print(f"[0] ENC_COV_MODES == {ENC_COV_MODES}")
check("three modes are registered", ENC_COV_MODES == ("diag", "lowrank", "full"))

print("\n[1] the structured modes nest 'diag' at a zero factor (the init state)")
md = build_vae("tree", dict(BASE), BUNDLE)
h = md._enc_hidden(counts, s)
mu_d, lv_d, f_d = md._posterior(h)
check("enc_cov defaults to 'diag' with no factor head",
      md.enc_cov == "diag" and f_d is None and md.enc_factor is None)
for mode in ("lowrank", "full"):
    m = build_vae("tree", dict(BASE, enc_cov=mode, enc_cov_rank=3), BUNDLE)
    m.load_state_dict(md.state_dict(), strict=False)   # same enc_mu/enc_logvar
    hh = m._enc_hidden(counts, s)
    mu, lv, fac = m._posterior(hh)
    check(f"{mode}: factor is exactly zero at init", float(fac.abs().max()) == 0.0)
    kl_s = float(m._kl_u(mu, lv, fac))
    kl_d = float(md._kl_u(mu, lv, None))
    check(f"{mode}: KL at zero factor == the diagonal KL",
          abs(kl_s - kl_d) < 1e-4, f"{kl_s:.6f} vs {kl_d:.6f}")

print("\n[2] the analytic KL matches torch.distributions on a RANDOM factor")
for mode, rank in (("lowrank", 3), ("full", 0)):
    m = build_vae("tree", dict(BASE, enc_cov=mode, enc_cov_rank=rank or 4), BUNDLE)
    with torch.no_grad():                     # break the zero init
        m.enc_factor.weight.normal_(0, 0.5)
        m.enc_factor.bias.normal_(0, 0.5)
    hh = m._enc_hidden(counts, s)
    mu, lv, fac = m._posterior(hh)
    Sig = sigma_of(m, mu, lv, fac)
    q = torch.distributions.MultivariateNormal(mu, covariance_matrix=Sig)
    p_ = torch.distributions.MultivariateNormal(
        torch.zeros(L), covariance_matrix=torch.eye(L))
    ref = float(torch.distributions.kl_divergence(q, p_).mean())
    got = float(m._kl_u(mu, lv, fac))
    check(f"{mode}: analytic KL == kl_divergence(MVN, N(0,I))",
          abs(got - ref) / max(abs(ref), 1e-9) < 1e-5, f"{got:.6f} vs {ref:.6f}")

    n_draw, row = 40_000, 0
    big_mu = mu[row:row + 1].expand(n_draw, -1)
    big_lv = lv[row:row + 1].expand(n_draw, -1)
    big_f = fac[row:row + 1].expand(n_draw, *fac.shape[1:])
    with torch.no_grad():
        U = m._reparam_q(big_mu, big_lv, big_f)
    emp = torch.cov(U.T)
    rel = float((emp - Sig[row]).abs().max() / Sig[row].abs().max())
    check(f"{mode}: the reparameterised draw has covariance Sigma (MC)",
          rel < 0.06, f"max rel dev {rel:.4f} over {n_draw} draws")

print("\n[3] the factor head trains (zero-init is a warm start, not a fixed point)")
for mode in ("lowrank", "full"):
    m = build_vae("tree", dict(BASE, enc_cov=mode, enc_cov_rank=3), BUNDLE)
    loss, _ = m.elbo(counts, s, beta=1.0, n_train=B, subj=subj)
    loss.backward()
    g = float(m.enc_factor.weight.grad.abs().max())
    check(f"{mode}: d(loss)/d(factor head) is nonzero at init", g > 0, f"max|grad| {g:.3e}")
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    for _ in range(40):
        l2, _ = m.elbo(counts, s, beta=1.0, n_train=B, subj=subj)
        opt.zero_grad(); l2.backward(); opt.step()
    moved = float(m.enc_factor.weight.abs().max())
    check(f"{mode}: the factor moves off zero under optimization", moved > 1e-4,
          f"max|W| {moved:.3e}")

print("\n[4] every model family accepts the axis")
for mtype in ("tree", "flat", "dm_tree", "dm_flat", "ltn_cov", "ln_cov"):
    for mode in ENC_COV_MODES:
        try:
            kw = dict(BASE, enc_cov=mode, enc_cov_rank=3)
            m = build_vae(mtype, kw, BUNDLE)
            l3, d3 = m.elbo(counts, s, beta=1.0, n_train=B, subj=subj)
            l3.backward()
            ok, why = torch.isfinite(l3).item(), ""
        except Exception as exc:                                    # noqa: BLE001
            ok, why = False, str(exc)[:70]
        check(f"{mtype:8s} enc_cov={mode:8s} elbo+backward", ok, why)

print("\n[5] the unsound combinations are refused")
try:
    build_vae("dm_tree", dict(BASE, enc_cov="full", free_bits=0.25), BUNDLE).elbo(
        counts, s, beta=1.0, n_train=B, subj=subj)
    check("free_bits + a structured posterior is refused", False)
except ValueError as exc:
    check("free_bits + a structured posterior is refused", True, str(exc)[:60])
try:
    build_vae("tree", dict(BASE, enc_cov="lowrank", u_prior="learned_mog"), BUNDLE)
    check("a learned u prior + a structured posterior is refused", False)
except ValueError as exc:
    check("a learned u prior + a structured posterior is refused", True, str(exc)[:60])

print()
if FAILURES:
    print(f"{len(FAILURES)} FAILURES: {FAILURES}")
    sys.exit(1)
print("all encoder-covariance checks passed")
