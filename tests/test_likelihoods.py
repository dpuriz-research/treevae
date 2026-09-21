"""Numerical verification of the LTN / DTM / DTMM / MB-GAN implementations
against their defining mathematics."""
import sys
sys.path.insert(0, "src")
import math
import numpy as np
import torch
from scipy.stats import betabinom, binom, multinomial

from treevae.tree import (ltn_log_likelihood, empirical_psi,
                          tree_ratio_to_proportions)
from treevae.dm import betabinom_tree_loglik
from components import masked_composition_log_prob

torch.manual_seed(0); np.random.seed(0)
K = 6
n = K - 1
left = torch.zeros(n, K); parent = torch.zeros(n, K)
for i in range(n):
    left[i, i] = 1.0
    parent[i, i:] = 1.0

ok = []
def check(name, cond, detail=""):
    ok.append(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  — {detail}" if detail else ""))

print("\n[1] LTN (Wang, Mao & Ma 2021): tree-binomial factorisation == flat multinomial")
psi = torch.randn(4, n)
props = tree_ratio_to_proportions(psi, left, parent)
check("tree_ratio_to_proportions lands on the simplex",
      bool(torch.allclose(props.sum(-1), torch.ones(4), atol=1e-6)))
x = torch.distributions.Multinomial(2000, probs=props).sample()
ltn = ltn_log_likelihood(x, psi, left, parent)
flat = (x * props.clamp_min(1e-30).log()).sum(-1)      # multinomial kernel
check("sum of per-node Binomial log-liks == flat Multinomial kernel",
      bool(torch.allclose(ltn, flat, atol=1e-3)),
      f"max|diff| = {float((ltn - flat).abs().max()):.2e}")

# against scipy, node by node, including the dropped binomial coefficient
yl = (x @ left.t()).numpy(); yp = (x @ parent.t()).numpy()
theta = torch.sigmoid(psi).numpy()
sp = np.zeros(4)
for i in range(4):
    for a in range(n):
        if yp[i, a] > 0:
            sp[i] += binom.logpmf(yl[i, a], yp[i, a], theta[i, a])
            sp[i] -= math.lgamma(yp[i, a] + 1) - math.lgamma(yl[i, a] + 1) \
                     - math.lgamma(yp[i, a] - yl[i, a] + 1)      # drop the coefficient
check("matches scipy.binom node-by-node (coefficient dropped)",
      bool(np.allclose(sp, ltn.numpy(), atol=1e-3)),
      f"max|diff| = {np.abs(sp - ltn.numpy()).max():.2e}")

print("\n[1b] Decoder-gated ZI: exact marginal of the generated support mask")
# With K=3 and x=(4,0,6), only taxon 1 may be either available or structurally
# absent. Enumerate it independently here (rather than calling the implementation
# under test) to pin the probability model: Bernoulli survival, conditioned on a
# non-empty mask, then a multinomial over the surviving renormalised composition.
x_zi = torch.tensor([[4.0, 0.0, 6.0]])
p_zi = torch.tensor([[0.2, 0.3, 0.5]])
g_zi = torch.tensor([[0.7, -0.4, 0.2]])  # structural-zero logits
q_zi = torch.sigmoid(-g_zi)[0]
manual_terms = []
for alive_middle in (0.0, 1.0):
    m = torch.tensor([1.0, alive_middle, 1.0])
    p_m = p_zi[0] * m
    p_m = p_m / p_m.sum()
    gate_p = q_zi[0] * q_zi[2] * (q_zi[1] if alive_middle else 1 - q_zi[1])
    abund_p = torch.exp((x_zi[0] * p_m.clamp_min(1e-30).log()).sum())
    manual_terms.append(gate_p * abund_p)
manual = torch.log(sum(manual_terms) / (1 - (1 - q_zi).prod()))
ours = masked_composition_log_prob(x_zi, p_zi, g_zi)
check("mask likelihood exactly marginalises compatible masks",
      bool(torch.allclose(ours[0], manual, atol=1e-6)),
      f"ours {float(ours[0]):.6f} vs manual {float(manual):.6f}")

print("\n[2] round trip: empirical_psi -> tree_ratio_to_proportions recovers composition")
p_true = torch.distributions.Dirichlet(torch.ones(K) * 3).sample((8,))
cnt = torch.distributions.Multinomial(200000, probs=p_true).sample()
rt = tree_ratio_to_proportions(empirical_psi(cnt, left, parent), left, parent)
err = float((rt - cnt / cnt.sum(-1, keepdim=True)).abs().max())
check("psi-hat round trip reproduces the observed composition", err < 2e-3,
      f"max|diff| = {err:.2e}")

print("\n[3] DTM (Dirichlet-tree multinomial): per-node Beta-Binomial")
a = torch.rand(4, n) * 3 + 0.5
b = torch.rand(4, n) * 3 + 0.5
dtm = betabinom_tree_loglik(x, a, b, left, parent)
sp = np.zeros(4)
for i in range(4):
    for j in range(n):
        if yp[i, j] > 0:
            sp[i] += betabinom.logpmf(yl[i, j], yp[i, j], a[i, j].item(), b[i, j].item())
            sp[i] -= math.lgamma(yp[i, j] + 1) - math.lgamma(yl[i, j] + 1) \
                     - math.lgamma(yp[i, j] - yl[i, j] + 1)
check("matches scipy.betabinom node-by-node (coefficient dropped)",
      bool(np.allclose(sp, dtm.numpy(), atol=1e-3)),
      f"max|diff| = {np.abs(sp - dtm.numpy()).max():.2e}")

# DTM -> LTN limit: as the Beta concentration a+b -> inf at fixed mean, the
# Beta-Binomial collapses onto the Binomial with theta = a/(a+b). Run in float64:
# the check differences lgamma(y+a) against lgamma(y+a+b) with a ~ 1e7, which in
# float32 is pure catastrophic cancellation (the error goes NON-monotonic and
# blows up past conc ~1e5) -- an artifact of the test, not of the likelihood.
l64, p64 = left.double(), parent.double()
psi64, x64 = psi.double(), x.double()
ltn64 = ltn_log_likelihood(x64, psi64, l64, p64)
th64 = torch.sigmoid(psi64)
dmax = {}
for conc in (1e3, 1e5, 1e7, 1e9):
    aa, bb_ = th64 * conc, (1 - th64) * conc
    dmax[conc] = float((betabinom_tree_loglik(x64, aa, bb_, l64, p64) - ltn64).abs().max())
    print(f"      conc={conc:.0e}:  max|DTM - LTN| = {dmax[conc]:.3e}")
check("DTM -> LTN as the Beta concentration -> infinity (float64)",
      dmax[1e9] < 1e-3 and dmax[1e9] < dmax[1e5] < dmax[1e3],
      "monotone convergence to the Binomial")

print("\n[3b] TreeRatioVAE(psi_dist='dirichlet') == TreeDMVAE (same architecture)")
# psi_dist="dirichlet" (with psi_explicit_effects=False, so no eps latent --
# matching TreeDMVAE, which has no eps latent at all) installs the exact same
# dec_ab head shape TreeDMVAE builds (cond_dim == hidden when
# psi_eps_to_mlp=False), reuses the exact same betabinom_tree_loglik function
# (relocated to tree.py, imported by both dm.py and model.py -- not
# duplicated), and shares the same _init_common scaffold for everything else
# (enc, dec, u->z, gate). So the two should be ARCHITECTURALLY IDENTICAL --
# copying TreeDMVAE's weights into a psi_dist="dirichlet" TreeRatioVAE should
# leave zero missing/unexpected keys, and elbo() on the same input under the
# same seed should match exactly. This is the same "pinned equivalence"
# pattern section [4] below uses for LTNCovVAE <-> TreeRatioVAE(psi_cov=...).
from treevae.dm import TreeDMVAE                                        # noqa: E402
from treevae.model import TreeRatioVAE                                  # noqa: E402

_K3, _NB3, _B3, _D3 = 9, 3, 20, 500
_n3 = _K3 - 1
_l3 = torch.zeros(_n3, _K3); _p3 = torch.zeros(_n3, _K3)
for _i3 in range(_n3):
    _l3[_i3, _i3] = 1.0; _p3[_i3, _i3:] = 1.0
_pr3 = torch.distributions.Dirichlet(torch.ones(_K3)).sample((_B3,))
_cnt3 = torch.distributions.Multinomial(_D3, probs=_pr3).sample()
_s3 = torch.randint(0, _NB3, (_B3,))
_base3 = dict(K=_K3, n_batches=_NB3, latent_dim=4, hidden=16, n_layers=1,
             count_depth=_D3, n_nodes=_n3, left_mask=_l3, parent_mask=_p3,
             zero_inflated=False)

torch.manual_seed(0)
_dtm3 = TreeDMVAE(**_base3)
torch.manual_seed(0)
_trd3 = TreeRatioVAE(**_base3, psi_dist="dirichlet", psi_explicit_effects=False)

_missing3, _unexpected3 = _trd3.load_state_dict(_dtm3.state_dict(), strict=False)
check("TreeRatioVAE(psi_dist='dirichlet', psi_explicit_effects=False) has the "
     "IDENTICAL parameter set to TreeDMVAE",
     not _missing3 and not _unexpected3,
     f"missing={list(_missing3)} unexpected={list(_unexpected3)}")

torch.manual_seed(1); _loss_dtm3, _diag_dtm3 = _dtm3.elbo(_cnt3, _s3, beta=1.0, n_train=_B3)
torch.manual_seed(1); _loss_trd3, _diag_trd3 = _trd3.elbo(_cnt3, _s3, beta=1.0, n_train=_B3)
check("TreeRatioVAE(psi_dist='dirichlet') elbo() == TreeDMVAE's (weights copied)",
      abs(float(_loss_dtm3) - float(_loss_trd3)) < 1e-4,
      f"loss {float(_loss_dtm3):.6f} vs {float(_loss_trd3):.6f}")
check("...and recon_abund matches too (shared betabinom_tree_loglik)",
      abs(float(_diag_dtm3["recon_abund"]) - float(_diag_trd3["recon_abund"])) < 1e-4,
      f"{float(_diag_dtm3['recon_abund']):.6f} vs {float(_diag_trd3['recon_abund']):.6f}")

print("\n[4] LTN node covariance (arXiv 2106.15051 sec 2.3/3.1): diag vs graphical lasso")
from treevae.ltn_cov import DiagNodeCov, GLassoNodeCov
from torch.distributions import MultivariateNormal, kl_divergence

torch.manual_seed(0)
H, Bc = 5, 4
mu_q = torch.randn(Bc, n)
lv_q = torch.randn(Bc, n) * 0.5
q = MultivariateNormal(mu_q, torch.diag_embed(lv_q.exp()))

gl = GLassoNodeCov(n, H, glasso_lambda=3.0)
with torch.no_grad():
    gl.lower.normal_(0, 0.3); gl.raw_diag.normal_(0.5, 0.2)
A = gl.chol_precision().detach()
Omega = A @ A.t()
Sigma = torch.linalg.inv(Omega)
with torch.no_grad():
    ours = float(gl.kl(mu_q, lv_q))
ref = float(kl_divergence(q, MultivariateNormal(torch.zeros(n), Sigma.expand(Bc, n, n))).mean())
check("glasso KL(q ‖ N(0, Omega^-1)) matches torch.distributions",
      abs(ours - ref) < 1e-4, f"ours {ours:.6f} vs {ref:.6f}")

dg = DiagNodeCov(n, H)
with torch.no_grad():
    dg.log_d.normal_(0, 0.5)
    ours_d = float(dg.kl(mu_q, lv_q))
ref_d = float(kl_divergence(q, MultivariateNormal(
    torch.zeros(n), torch.diag(dg._d().detach()).expand(Bc, n, n))).mean())
check("diag KL(q ‖ N(0, diag(d))) matches torch.distributions",
      abs(ours_d - ref_d) < 1e-4, f"ours {ours_d:.6f} vs {ref_d:.6f}")

# The two arms must NEST EXACTLY. This is what makes the diag-vs-glasso h^2
# comparison attributable to cross-node correlation alone: with Omega's
# off-diagonals at zero the heavy model IS the light model, so nothing else
# (parameterization, KL constants, the residual's role in the ELBO) differs.
gz = GLassoNodeCov(n, H, glasso_lambda=0.0)
with torch.no_grad():
    gz.lower.zero_()
    Az = gz.chol_precision()
    dz = DiagNodeCov(n, H); dz.log_d.copy_((1.0 / Az.diagonal() ** 2).log())
    nest = abs(float(gz.kl(mu_q, lv_q)) - float(dz.kl(mu_q, lv_q)))
check("glasso with zero off-diagonals == diag node-for-node", nest < 1e-5,
      f"|diff| = {nest:.2e}")

with torch.no_grad():
    draws = gl.sample_prior(400_000, "cpu")
emp = (draws.T @ draws) / draws.shape[0]
cov_err = float((emp - Sigma).abs().max())
check("sample_prior draws have covariance Omega^-1", cov_err < 0.05,
      f"max|empirical - Sigma| = {cov_err:.2e} (‖Sigma‖max = {float(Sigma.abs().max()):.2f})")

# Wang (2012): -log p(Omega|lam) = lam*sum_{j<j'}|w_jj'| + (lam/2)*sum_j w_jj
pen_ref = 3.0 * sum(abs(float(Omega[i, j])) for i in range(n) for j in range(n) if i < j) \
          + 1.5 * float(Omega.diagonal().sum())
with torch.no_grad():
    pen = float(gl.penalty())
check("gLasso penalty == Wang (2012) prior (DE off-diagonal + EXP diagonal)",
      abs(pen - pen_ref) < 1e-3, f"ours {pen:.4f} vs {pen_ref:.4f}")

# The covariance family lives in TreeRatioVAE now; LTNCovVAE is kept only so
# checkpoints trained before the consolidation still load. If the two ever drift
# apart, every "ltn_cov" result silently stops being comparable to a `tree` cell
# carrying the same psi_cov -- so pin the equivalence.
from treevae.model import TreeRatioVAE                                  # noqa: E402
from treevae.ltn_cov import LTNCovVAE                                   # noqa: E402

_K, _NB, _B, _D = 10, 3, 24, 500
_n = _K - 1
_l = torch.zeros(_n, _K); _p = torch.zeros(_n, _K)
for _i in range(_n):
    _l[_i, _i] = 1.0; _p[_i, _i:] = 1.0
_pr = torch.distributions.Dirichlet(torch.ones(_K)).sample((_B,))
_cnt = torch.distributions.Multinomial(_D, probs=_pr).sample()
_s = torch.randint(0, _NB, (_B,))
_base = dict(K=_K, n_batches=_NB, latent_dim=4, hidden=16, n_layers=1,
             count_depth=_D, n_nodes=_n, left_mask=_l, parent_mask=_p,
             uz_type="mhattn", uz_kwargs={"n_ctx": 4}, zero_inflated=False)
for _mode in ("diag", "glasso"):
    torch.manual_seed(0)
    _a = LTNCovVAE(**_base, psi_cov=_mode, glasso_lambda=10.0)
    torch.manual_seed(0)
    _b = TreeRatioVAE(**_base, psi_explicit_effects=True, psi_cov=_mode,
                      glasso_lambda=10.0, psi_cov_effect=False)
    torch.manual_seed(1); _la, _ = _a.elbo(_cnt, _s, beta=1.0, n_train=_B)
    torch.manual_seed(1); _lb, _ = _b.elbo(_cnt, _s, beta=1.0, n_train=_B)
    _ka = {k.replace("psi_cov.", "COV.") for k in _a.state_dict()}
    _kb = {k.replace("psi_residual.", "COV.") for k in _b.state_dict()}
    check(f"TreeRatioVAE(psi_cov={_mode!r}) == LTNCovVAE({_mode!r})",
          _ka == _kb and abs(float(_la) - float(_lb)) < 1e-6,
          f"loss {float(_la):.6f} vs {float(_lb):.6f}")

# The FLAT twin of the same pinned equivalence: FlatVAE under
# logit_dist="legacy" IS LNCovVAE, over all four covariance shapes. Lived in
# test_pln.py [5b] until 2026-09-08, when that file became a test of the
# PLN family proper (pln.py stopped being a pair of LN/LTN subclasses); it is
# the same guarantee as the tree-side check above and belongs next to it.
from treevae.model import FlatVAE, PSI_COV_MODES                        # noqa: E402
from treevae.ltn_cov import LNCovVAE                                    # noqa: E402

_flat_base = dict(K=_K, n_batches=_NB, latent_dim=4, hidden=16, n_layers=1,
                  count_depth=_D, uz_type="mhattn", uz_kwargs={"n_ctx": 4},
                  zero_inflated=False)
for _mode in PSI_COV_MODES:
    _a = FlatVAE(**_flat_base, logit_cov=_mode, logit_dist="legacy",
                 logit_explicit_effects=True)
    _b = LNCovVAE(**_flat_base, psi_cov=_mode)
    _ka = {k.replace("logit_residual.", "COV.") for k in _a.state_dict()}
    _kb = {k.replace("psi_cov.", "COV.") for k in _b.state_dict()}
    _na = sum(q.numel() for q in _a.parameters())
    _nb_ = sum(q.numel() for q in _b.parameters())
    check(f"FlatVAE(logit_cov={_mode!r}, legacy) == LNCovVAE({_mode!r})",
          _ka == _kb and _na == _nb_,
          f"{_na} vs {_nb_} params; sym diff {sorted(_ka ^ _kb)[:3]}")

# "diag" is numerically the rank-0 low-rank prior -- named separately so configs
# can say what they mean, but it must stay the same distribution.
from treevae.model import _PsiResidual, DiagNodeCov                     # noqa: E402
torch.manual_seed(0)
_mu, _lv = torch.randn(4, _n), torch.randn(4, _n) * 0.4
_r0, _dg = _PsiResidual(_n, hidden=6, rank=0), DiagNodeCov(_n, 6)
with torch.no_grad():
    _d = torch.randn(_n) * 0.5
    _r0.log_d.copy_(_d); _dg.log_d.copy_(_d)
    _k0, _k1 = float(_r0.kl(_mu, _lv)), float(_dg.kl(_mu, _lv))
check("psi_cov='diag' == psi_cov='lowrank' at rank 0", abs(_k0 - _k1) < 1e-6,
      f"KL {_k0:.6f} vs {_k1:.6f}")

print("\n[5] psi_hetero: Sigma(z) = L(z)L(z)^T + diag(d(z)) is NOT accidentally diagonal")
# THE CONTRACT: every term of the Woodbury KL is degree >=2 in L, so dKL/dL is
# identically 0 at L = 0. A zero-initialised L block is therefore a PERMANENT
# fixed point -- the factor never leaves it and Sigma(z) silently collapses to
# diag(d(z)). This shipped that way and a fitted vatanen run had max|L| = 0.0
# exactly. Assert both halves: L starts nonzero, AND the gradient reaches it.
from treevae.model import HeteroLowRankCov                              # noqa: E402

_hn, _hh, _hr, _hb = 15, 32, 4, 64
torch.manual_seed(0)
_het = HeteroLowRankCov(_hn, _hh, dec_hidden=_hh, rank=_hr)
_nr = _hn * _hr
_hmu = torch.randn(_hb, _hn)
_hlv = torch.randn(_hb, _hn) * 0.1 - 2.0
_hcond = torch.randn(_hb, _hh)

_Lz, _dz = _het.prior_params(_hcond)
check("L(z) is nonzero at init (L = 0 has zero KL-gradient forever)",
      float(_Lz.abs().max()) > 0, f"max|L| = {float(_Lz.abs().max()):.3e}")
check("d(z) starts at 1 (log-d block still zero-initialised)",
      bool(torch.allclose(_dz, torch.ones_like(_dz), atol=1e-6)),
      f"mean d = {float(_dz.mean()):.6f}")
# ...and the low-rank part is still negligible against that diagonal, so the
# symmetry is broken without disturbing the conditioning of Sigma at init.
_lr_diag = float((_Lz.pow(2).sum(-1)).max())
check("low-rank contribution to diag(Sigma) is << 1 at init", _lr_diag < 1e-2,
      f"max diag(L L^T) = {_lr_diag:.3e}")

_het.kl(_hmu, _hlv, cond=_hcond).backward()
_gw = _het.prior_head.weight.grad
_gb = _het.prior_head.bias.grad
_gL = max(float(_gw[:_nr].abs().max()), float(_gb[:_nr].abs().max()))
check("KL gradient reaches the L block", _gL > 1e-8, f"max|dKL/dL-block| = {_gL:.3e}")
check("KL gradient reaches the log-d block",
      float(_gw[_nr:].abs().max()) > 1e-8,
      f"max|dKL/dlogd-block| = {float(_gw[_nr:].abs().max()):.3e}")

# The failure mode is only visible after OPTIMISATION: assert L actually moves.
torch.manual_seed(0)
_het2 = HeteroLowRankCov(_hn, _hh, dec_hidden=_hh, rank=_hr)
_L0 = _het2.prior_params(_hcond)[0].detach().clone()
_opt = torch.optim.Adam(_het2.parameters(), lr=1e-2)
for _ in range(50):
    _opt.zero_grad(); _het2.kl(_hmu, _hlv, cond=_hcond).backward(); _opt.step()
_L1 = _het2.prior_params(_hcond)[0].detach()
check("L(z) grows under training (not pinned at its init)",
      float(_L1.abs().mean()) > 3 * float(_L0.abs().mean()),
      f"mean|L| {float(_L0.abs().mean()):.3e} -> {float(_L1.abs().mean()):.3e}")

# rank-0 ("diag") must stay exactly diagonal -- the init must not invent a factor.
torch.manual_seed(0)
_hd = HeteroLowRankCov(_hn, _hh, dec_hidden=_hh, rank=0)
check("psi_hetero psi_cov='diag' (rank 0) has no L block at all",
      _hd.prior_params(_hcond)[0].numel() == 0
      and _hd.prior_head.out_features == _hn)

print("\n[5b] _ConditionalOutputCov (psi_dist='gaussian' two-stage draw)")
# Unlike HeteroLowRankCov above, this module's L only ever appears inside the
# RECONSTRUCTION likelihood via a reparameterized sample that is degree-1 in L
# (psi = mean + L @ w_r + sqrt(d) * w_k), never inside a KL (degree >=2 in L,
# section [5]'s failure mode) -- so d(loss)/dL at L=0 is generically nonzero
# and zero-init would likely already be safe here. Verified anyway, for parity
# with section [5], driven by a full elbo().backward() (this module has no KL
# of its own to call directly) using the existing _base/_cnt/_s/_B fixture
# from section [4] above.
from treevae.model import _ConditionalOutputCov                         # noqa: E402,F401 (imported for isinstance/attr access below)

torch.manual_seed(0)
_mg = TreeRatioVAE(**_base, psi_dist="gaussian", psi_explicit_effects=True,
                   psi_noise_rank=4)
_nr_g = _mg.psi_out_cov.n_out * _mg.psi_out_cov.rank
_cond0 = torch.randn(_B, _base["hidden"])
_L0g, _d0g = _mg.psi_out_cov.prior_params(_cond0)
check("L is nonzero at init", float(_L0g.abs().max()) > 0,
      f"max|L| = {float(_L0g.abs().max()):.3e}")
check("d starts at 1 (log-d block still zero-initialised)",
      bool(torch.allclose(_d0g, torch.ones_like(_d0g), atol=1e-6)),
      f"mean d = {float(_d0g.mean()):.6f}")

_loss_g, _ = _mg.elbo(_cnt, _s, beta=1.0, n_train=_B)
_loss_g.backward()
_gw_g = _mg.psi_out_cov.head.weight.grad
_gL_g = float(_gw_g[:_nr_g].abs().max())
check("reconstruction gradient (elbo().backward()) reaches the L block",
      _gL_g > 1e-8, f"max|d(loss)/dL-block| = {_gL_g:.3e}")
check("reconstruction gradient reaches the log-d block",
      float(_gw_g[_nr_g:].abs().max()) > 1e-8,
      f"max|d(loss)/dlogd-block| = {float(_gw_g[_nr_g:].abs().max()):.3e}")

torch.manual_seed(0)
_mg2 = TreeRatioVAE(**_base, psi_dist="gaussian", psi_explicit_effects=True,
                    psi_noise_rank=4)
_Lslice = slice(0, _mg2.psi_out_cov.n_out * _mg2.psi_out_cov.rank)
_L0g2 = _mg2.psi_out_cov.head.weight[_Lslice].detach().abs().mean().item()
_opt_g = torch.optim.Adam(_mg2.parameters(), lr=1e-2)
for _ in range(50):
    _opt_g.zero_grad()
    _l_g, _ = _mg2.elbo(_cnt, _s, beta=1.0, n_train=_B)
    _l_g.backward()
    _opt_g.step()
_L1g2 = _mg2.psi_out_cov.head.weight[_Lslice].detach().abs().mean().item()
check("L moves under real optimization (not pinned at its init)",
      abs(_L1g2 - _L0g2) > 1e-4,
      f"mean|L-block weight| {_L0g2:.3e} -> {_L1g2:.3e}")

print("\n[6] MB-GAN: WGAN-GP objective")
from treevae.mbgan import MBGAN
g = MBGAN(K=K, n_batches=2, noise_dim=4, emb_dim=4, hidden=16, n_layers=1)
check("gp_lambda = 10 and n_critic = 5 (paper defaults)",
      g.gp_lambda == 10.0 and g.n_critic == 5)
pr = torch.distributions.Dirichlet(torch.ones(K)).sample((16,))
s = torch.randint(0, 2, (16,))
d_loss, diag = g.critic_loss(pr, s)
check("critic loss = E[D(fake)] - E[D(real)] + lambda*GP",
      bool(torch.allclose(d_loss, diag["d_fake"] - diag["d_real"] + 10.0 * diag["gp"],
                          atol=1e-5)))
check("W_est = E[D(real)] - E[D(fake)]",
      bool(torch.allclose(diag["w_est"], diag["d_real"] - diag["d_fake"], atol=1e-6)))
check("generator output is a valid composition",
      bool(torch.allclose(g.generate(0, 8).sum(-1), torch.ones(8), atol=1e-5)))
gu = MBGAN(K=K, n_batches=2, unconditional=True, noise_dim=4, emb_dim=4,
           hidden=16, n_layers=1)
check("unconditional=True drops the conditioning embeddings entirely",
      gu.G.cond.emb is None and gu.D.cond.emb is None)

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
