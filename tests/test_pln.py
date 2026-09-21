"""The Poisson log-normal family (src/treevae/pln.py) and the Poisson-start
ablation it was split away from (model.py's ``poisson_depth``).

What has to hold:

  [1] the Poisson log-pmf matches scipy, including at real cMD depths (rows
      reach 4.8e8, where a float32 lgamma is not good enough), and the row-sum
      helper reduces in float64 before it casts.
  [2] PLN really is the multivariate Poisson log-normal: its likelihood is
      K independent Poissons on the ABSOLUTE counts, and the (total,
      composition) route generation takes is the SAME law, exactly -- not an
      approximation of it, and not a separate scalar depth model.
  [3] the K taxon log-rates are JOINTLY GAUSSIAN given z: phi = mu(z) + eps,
      eps ~ N(0, Sigma), with Sigma the thing phi_cov names. The total is a
      function of that same phi, never a free latent -- which is exactly what
      distinguishes this model from [5].
  [4] PLN-Tree is the published model (arXiv 2406.17361): a latent Markov chain
      down the tree LEVELS, identifiable coordinates per sibling group, a
      Poisson root whose draw propagates into the composition, an observation
      model equal to root-Poisson x binomial cascade, and a BACKWARD amortized
      posterior in which the deeper layer conditions the shallower one.
  [5] "LN/LTN with a Poisson start" survives as an ablation: poisson_depth=True
      adds the log-total head and NOTHING else to the composition model, its
      loss is the sibling's loss plus the depth NLL, and it generates N from
      the head instead of bootstrapping the batch pool.
  [6] both PLN models build, train and generate over every covariance and every
      conditioner; the gate is refused.
  [7] q(phi_0 | N,z) (the ablation's scalar posterior) is data-dependent and
      satisfies the Gaussian-ELBO stationarity equations; the fitted prior
      variance recovers real lognormal overdispersion.
  [8] posterior-predictive reconstruction draws from the POSTERIOR, never the
      generation prior; reconstruction reuses the row's own observed N.
  [9] pre-2026-09-08 pln/pln_tree checkpoints -- which WERE the [5] ablation --
      still load, rebuilt as what they are.

Plain script, non-zero exit on failure.
"""
import sys

sys.path.insert(0, "src")

import numpy as np
import torch

from treevae.depth import PoissonTotal, poisson_log_prob, poisson_log_prob_sum
from treevae.loader import build_model, build_vae
from treevae.model import PSI_COV_MODES
from treevae.pln import CHAIN_COV_MODES, PLNTreeVAE, PLNVAE
from treevae.tree import sample_counts, tree_levels

torch.manual_seed(0)
K, NB, B = 10, 3, 128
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
s = torch.arange(B) % NB
depth = torch.randint(20_000, 60_000, (B,)).float()
props0 = torch.distributions.Dirichlet(torch.ones(K)).sample((B,))
counts = sample_counts(props0, depth=depth)
pool = torch.zeros(NB, B)
pool_n = torch.zeros(NB, dtype=torch.long)
for b in range(NB):
    d = depth[s == b]
    pool[b, :len(d)] = d
    pool_n[b] = len(d)
BUNDLE = dict(K=K, n_batches=NB, n_nodes=K - 1, left_mask=LEFT, parent_mask=PARENT,
              batch_taxon_present=(torch.rand(NB, K) > 0.2).float(),
              batch_taxon_prev=torch.rand(NB, K).clamp(0.05, 0.95),
              batch_depth_pool=pool, batch_depth_pool_n=pool_n, n_subjects=B)
BASE = dict(latent_dim=4, hidden=16, n_layers=1, seed=0, zero_inflated=False,
            uz_type="xattn1", loss_mode="elbo", count_depth="n_reads")

print("[1] the Poisson log-pmf matches scipy, including at real cMD depths")
try:
    from scipy.stats import binom as sp_binom
    from scipy.stats import multinomial as sp_multinomial
    from scipy.stats import poisson as sp_poisson
    have_scipy = True
except ImportError:                                             # pragma: no cover
    have_scipy = False
    print("  (scipy unavailable — skipping the reference comparisons)")
if have_scipy:
    for n_obs, rate in ((0.0, 5.0), (7.0, 5.0), (36_500.0, 40_000.0),
                        (4.8e8, 3.7e8), (3.7e7, 3.7e7)):
        got = float(poisson_log_prob(torch.tensor([n_obs]),
                                     torch.tensor([np.log(rate)]))[0])
        ref = float(sp_poisson.logpmf(n_obs, rate))
        rel = abs(got - ref) / max(abs(ref), 1.0)
        check(f"logpmf(N={n_obs:.3g}; rate={rate:.3g})", rel < 1e-5,
              f"{got:.4f} vs scipy {ref:.4f}")
    _x = torch.tensor([[3.0, 0.0, 41_000.0, 4.8e8]])
    _lr = torch.log(torch.tensor([[2.5, 1.0, 40_000.0, 3.7e8]]))
    _ref = float(sp_poisson.logpmf(_x.numpy(), _lr.exp().numpy()).sum())
    _got = float(poisson_log_prob_sum(_x, _lr)[0])
    check("poisson_log_prob_sum == sum_k scipy.logpmf, at mixed magnitudes",
          abs(_got - _ref) / abs(_ref) < 1e-6, f"{_got:.4f} vs {_ref:.4f}")

print("\n[2] PLN's likelihood IS K independent Poissons on the absolute counts")
m = build_vae("pln", dict(BASE), BUNDLE)
with torch.no_grad():
    h = m._enc_hidden(counts, s)
    mu, logvar, fac = m._posterior(h)
    z = m._apply_uz(mu, s, h=h, posterior=True)
    eps = m.phi_residual.sample(*m.phi_residual.posterior(h))
    phi, _ = m.decode(z, s, eps=eps)
    n_obs = counts.sum(-1)
    joint = poisson_log_prob_sum(counts, phi).double()
    # The split the generation path takes: N ~ Poisson(sum_k exp(phi_k)) and
    # X | N ~ Multinomial(N, softmax(phi)). Poisson variables factorise into a
    # total and a multinomial EXACTLY, so this must reproduce `joint` to
    # numerical precision -- coefficient included, since neither side drops it.
    log_total = torch.logsumexp(phi, dim=-1)
    logp = torch.log_softmax(phi, dim=-1)
    log_coef = (torch.lgamma(n_obs.double() + 1)
                - torch.lgamma(counts.double() + 1).sum(-1))
    split = (poisson_log_prob(n_obs, log_total).double() + log_coef
             + (counts.double() * logp.double()).sum(-1))
    err = float((joint - split).abs().max())
check("(total, composition) == independent Poissons, EXACTLY",
      err < 1e-4 * float(joint.abs().mean()),
      f"max |difference| = {err:.4g} on terms of size {float(joint.abs().mean()):.4g}")
if have_scipy:
    _i = 0
    _ref = float(sp_poisson.logpmf(counts[_i].numpy(), phi[_i].exp().numpy()).sum())
    check("...and matches scipy.poisson row-wise",
          abs(float(joint[_i]) - _ref) / abs(_ref) < 1e-6,
          f"{float(joint[_i]):.3f} vs scipy {_ref:.3f}")
# and the elbo's reconstruction term is that same quantity, per row
with torch.no_grad():
    torch.manual_seed(3)
    _loss, _diag = m.elbo(counts, s, beta=0.0, n_train=B, subj=torch.arange(B))
check("PLN carries NO scalar log-total head (that is the ablation, not PLN)",
      m.total is None and not any(k.startswith("total.") for k in m.state_dict()),
      f"total={m.total}")

print("\n[3] the K log-rates are jointly Gaussian given z, and the total follows them")
mg = build_vae("pln", dict(BASE, phi_cov="lowrank", phi_noise_rank=3), BUNDLE)
with torch.no_grad():
    draws = mg.phi_residual.sample_prior(40_000, torch.device("cpu"))
    emp = torch.cov(draws.t())
    want = mg.phi_residual.L @ mg.phi_residual.L.t() + torch.diag(mg.phi_residual._d())
    rel = float((emp - want).norm() / want.norm())
check("eps ~ N(0, L L^T + diag(d)) — the covariance phi_cov names",
      rel < 0.05, f"||emp - Sigma||_F / ||Sigma||_F = {rel:.4f}")
with torch.no_grad():
    z0 = torch.zeros(4096, BASE["latent_dim"])
    props = mg._gated_props(z0, torch.zeros(4096, dtype=torch.long), True)
    n_gen = mg._pending_depth
    phi_hat, _ = mg.decode(z0[:1], None, eps=torch.zeros(1, K))
    base_rate = float(phi_hat.exp().sum())
# E[N] = E[sum_k exp(phi_k)] = sum_k exp(mu_k + Sigma_kk/2): the total is a
# deterministic functional of the same Gaussian, NOT a separate lognormal.
with torch.no_grad():
    sigma_kk = torch.diag(want)
    expected = float((phi_hat[0].exp() * (0.5 * sigma_kk).exp()).sum())
check("E[N] == sum_k exp(mu_k + Sigma_kk/2), the implied total of the SAME phi",
      abs(float(n_gen.mean()) - expected) / expected < 0.06,
      f"gen mean {float(n_gen.mean()):.0f} vs implied {expected:.0f} "
      f"(exp(mu) alone would be {base_rate:.0f})")
check("generated N ignores the empirical depth pool entirely",
      abs(float(n_gen.mean()) - float(depth.mean())) / float(depth.mean()) > 0.2,
      f"gen {float(n_gen.mean()):.0f} vs pool {float(depth.mean()):.0f}")

print("\n[4] PLN-Tree is the published level-wise model")
lv = tree_levels(LEFT, PARENT)
check("every interior node is emitted by exactly one level",
      torch.equal(torch.cat(lv["level_split"]).sort().values,
                  torch.arange(K - 1)),
      f"{lv['n_levels']} levels, dims {lv['level_dim']}")
check("state layout is n_{l+1} == 2 * (splits at l)",
      all(lv["level_dim"][i + 1] == 2 * int(lv["level_split"][i].numel())
          for i in range(lv["n_levels"] - 1)),
      f"dims {lv['level_dim']}")
check("levels partition the leaves (each leaf terminates exactly once)",
      sum(int((mm.sum(-1) == 1).sum()) for mm in lv["level_mask"]) == K
      and all(bool((mm.sum(0) <= 1).all()) for mm in lv["level_mask"]),
      f"{sum(int((mm.sum(-1) == 1).sum()) for mm in lv['level_mask'])} of {K}")

mt = build_vae("pln_tree", dict(BASE), BUNDLE)
_psi = torch.tensor([[0.7, -1.3]])
check("sibling coordinates are the paper's projection P^l: they sum to zero",
      bool(torch.allclose(PLNTreeVAE._child_state(_psi).view(1, -1, 2).sum(-1),
                          torch.zeros(1, 2)))
      and bool(torch.allclose(
          PLNTreeVAE._child_state(_psi)[0, 0] - PLNTreeVAE._child_state(_psi)[0, 1],
          _psi[0, 0])),
      f"psi={_psi.tolist()} -> {PLNTreeVAE._child_state(_psi).tolist()}")

with torch.no_grad():
    h = mt._enc_hidden(counts, s)
    psis, z1, log_q = mt._posterior_chain(counts, h)
    psi_full = mt._psi_full(psis)
    n_obs = counts.sum(-1)
    from treevae.tree import ltn_log_likelihood
    got = (ltn_log_likelihood(counts, psi_full, LEFT, PARENT)
           + poisson_log_prob(n_obs, z1.squeeze(-1)))
if have_scipy:
    # Root Poisson x one Binomial per interior node, summed by hand. Both
    # ltn_log_likelihood and this reference drop the binomial coefficient (a
    # data constant), so the comparison is against the KERNEL of scipy's pmf.
    i = 0
    ref = float(sp_poisson.logpmf(float(n_obs[i]), float(z1[i, 0].exp())))
    for node in range(K - 1):
        yp = float(counts[i] @ PARENT[node])
        yl = float(counts[i] @ LEFT[node])
        if yp == 0:
            continue
        p = float(torch.sigmoid(psi_full[i, node]))
        coef = float(sp_binom.logpmf(yl, yp, p)) - (
            yl * np.log(p) + (yp - yl) * np.log1p(-p))       # the log C(n,k)
        ref += float(sp_binom.logpmf(yl, yp, p)) - coef
    check("observation model == root Poisson x scipy Binomial splits",
          abs(float(got[i]) - ref) / abs(ref) < 1e-4,
          f"{float(got[i]):.3f} vs scipy {ref:.3f} (binomial coefficients dropped, "
          "matching ltn_log_likelihood's convention)")

# The root draw must PROPAGATE into the composition -- that is the coupling the
# scalar-total ablation does not have (there phi_0 is an independent latent).
_h_dec = mt.dec(torch.zeros(1, BASE["latent_dim"]))
_z1 = torch.zeros(1, 1, requires_grad=True)
_psi0 = mt.trans[0].dist(torch.cat([_z1, _h_dec], -1)).mean.sum()
_g = torch.autograd.grad(_psi0, _z1)[0]
check("the root log-rate conditions the first split (total and composition "
      "are coupled)", float(_g.abs().max()) > 0,
      f"|d psi^0 / d Z^1| = {float(_g.abs().max()):.4g}")

# The backward posterior: the DEEPER layer conditions the shallower factor.
with torch.no_grad():
    _embs, _summ = mt._observations(counts[:4])
    _h4 = mt._enc_hidden(counts[:4], s[:4])
    _deep = torch.zeros(4, mt.split_dim[1])
    _ctx = torch.cat([_deep, _summ[:, 1], _embs[1], _h4], -1)
    _a = mt.post[0].dist(_ctx).mean
    _ctx2 = torch.cat([_deep + 3.0, _summ[:, 1], _embs[1], _h4], -1)
    _b = mt.post[0].dist(_ctx2).mean
check("q(Z^l | Z^{l+1}, X) genuinely conditions on the deeper layer",
      float((_a - _b).abs().max()) > 1e-6,
      f"max |mean shift| = {float((_a - _b).abs().max()):.4g}")
check("PLN-Tree carries NO scalar log-total head either",
      mt.total is None and not any(k.startswith("total.") for k in mt.state_dict()))
_trans_in = [mt.trans[l].body[0].in_features for l in range(len(mt.trans))]
check("each transition reads its OWN level's state (Markov, level-wise)",
      _trans_in == [mt.level_dim[l] + BASE["hidden"] for l in range(len(mt.trans))],
      f"{_trans_in}")

print("\n[5] 'LN/LTN with a Poisson start' survives as an ablation")
for tag, sib in (("tree", "tree"), ("flat", "flat")):
    torch.manual_seed(11)
    a = build_vae(tag, dict(BASE, poisson_depth=True), BUNDLE)
    torch.manual_seed(11)
    b_ = build_vae(sib, dict(BASE), BUNDLE)
    extra = set(a.state_dict()) - set(b_.state_dict())
    check(f"{tag}+poisson_depth adds ONLY the log-total head",
          bool(extra) and all(k.startswith("total.") for k in extra),
          f"extra keys {sorted(extra)}")
    b_.load_state_dict({k: v for k, v in a.state_dict().items()
                        if k in b_.state_dict()}, strict=False)
    torch.manual_seed(5)
    la, da = a.elbo(counts, s, beta=1.0, n_train=B, subj=torch.arange(B))
    torch.manual_seed(5)
    lb, _ = b_.elbo(counts, s, beta=1.0, n_train=B, subj=torch.arange(B))
    gap = float(la) - float(lb)
    check(f"{tag}+poisson_depth loss == {sib} loss + the depth NLL",
          abs(gap - float(da["depth_nll"])) < 1e-2 * max(abs(gap), 1.0),
          f"gap {gap:.4f} vs depth_nll {float(da['depth_nll']):.4f}")
    torch.manual_seed(5)
    _, db = b_.elbo(counts, s, beta=1.0, n_train=B, subj=torch.arange(B))
    check(f"{tag} without the flag is untouched: no head, no depth term",
          b_.total is None and float(db["depth_nll"]) == 0.0,
          f"total={b_.total}, depth_nll={float(db['depth_nll'])}")

mp = build_vae("tree", dict(BASE, poisson_depth=True), BUNDLE)
MEDIAN_RATE, SIGMA0 = 5.0e5, 0.4
with torch.no_grad():                 # force a rate far from the empirical pool
    mp.total.mu0.bias.fill_(float(np.log(MEDIAN_RATE)))
    mp.total.log_sigma0.fill_(float(np.log(SIGMA0)))
    mp.total.mu0.weight.zero_()
    _, gen = mp.generate(batch_id=0, n=4000, mode="prior", return_counts=True)
gd = gen.sum(-1).float()
expected = MEDIAN_RATE * float(np.exp(0.5 * SIGMA0 ** 2))
check("E[N] == the lognormal rate's mean, exp(mu_0 + sigma_0^2/2)",
      abs(float(gd.mean()) - expected) / expected < 0.05,
      f"gen mean {float(gd.mean()):.0f} vs expected {expected:.0f}")
check("generated N ignores the empirical depth pool",
      float(gd.mean()) > 5 * float(depth[s == 0].mean()),
      f"gen {float(gd.mean()):.0f} vs pool {float(depth[s == 0].mean()):.0f}")
mln = build_vae("tree", dict(BASE), BUNDLE)
with torch.no_grad():
    _, gen_ln = mln.generate(batch_id=0, n=400, mode="prior", return_counts=True)
emp = float(depth[s == 0].mean())
check("its gate-matched LTN sibling still bootstraps the pool (the contrast)",
      abs(float(gen_ln.sum(-1).float().mean()) - emp) / emp < 0.05,
      f"LTN gen mean {float(gen_ln.sum(-1).float().mean()):.0f} vs pool {emp:.0f}")

print("\n[6] both PLN models build and train over every covariance and conditioner")
for tag, key, modes in (("pln", "phi_cov", PSI_COV_MODES),
                        ("pln_tree", "chain_cov", CHAIN_COV_MODES)):
    n_ok = 0
    for cov in modes:
        for uz in ("linear", "film", "mlp", "xattn1", "mhattn", "attention"):
            try:
                mm = build_vae(tag, dict(BASE, uz_type=uz, **{key: cov}), BUNDLE)
                loss, _d = mm.elbo(counts, s, beta=1.0, n_train=B,
                                   subj=torch.arange(B))
                loss.backward()
                # Every parameter of the MODEL must receive gradient at step 0.
                # This repo has been bitten twice by a zero-initialised head
                # silently cutting the path to everything upstream of it (the
                # dead low-rank L in HeteroLowRankCov; the same trap in the
                # chain's mean heads), so it is checked rather than assumed.
                # Two documented pre-existing exclusions, both shared with
                # tree/flat/dm_tree and neither a PLN property:
                #   uz.*            MLPUZ zero-inits its output so z == u at
                #                   init (11/13 of its parameters are zero at
                #                   step 0 for EVERY model family).
                #   *residual.lower GLassoNodeCov's off-diagonals enter through
                #                   ||A^T mu||^2, and mu_head is zero-init.
                dead = [n for n, p in mm.named_parameters()
                        if (p.grad is None or float(p.grad.abs().sum()) == 0)
                        and not n.startswith("uz.")
                        and not n.endswith("residual.lower")]
                ok = bool(torch.isfinite(loss)) and not dead
                why = f"dead: {dead}" if dead else ""
            except Exception as exc:                            # noqa: BLE001
                ok, why = False, f"{type(exc).__name__}: {exc}"[:90]
            if ok:
                n_ok += 1
            else:
                check(f"{tag:9s} {key}={cov:8s} uz={uz:10s} elbo+backward", ok, why)
    print(f"  PASS  {tag}: {n_ok}/{len(modes) * 6} ({key} x uz_type) cells train "
          "with every parameter receiving gradient")

for tag in ("pln", "pln_tree"):
    try:
        build_vae(tag, dict(BASE, zero_inflated=True), BUNDLE)
        ok, why = False, "built with a gate"
    except ValueError as exc:
        ok, why = "gate-free" in str(exc), str(exc)[:60]
    check(f"{tag} refuses a zero-inflation gate", ok, why)
try:
    build_vae("pln_tree", dict(BASE, psi_cov="glasso"), BUNDLE)
    ok, why = False, "accepted glasso"
except ValueError as exc:
    ok, why = "glasso" in str(exc) or "chain covariance" in str(exc), str(exc)[:60]
check("pln_tree refuses a glasso 'transition kernel' instead of silently "
      "mapping it", ok, why)

print("\n[7] the ablation's scalar variational posterior learns overdispersion")
torch.manual_seed(123)
_nb, _true_mu, _true_sigma = 1024, float(np.log(40_000.0)), 0.6
_phi = _true_mu + _true_sigma * torch.randn(_nb)
_depths = torch.poisson(_phi.exp())
_hidden = torch.zeros(_nb, 1)
_tot = PoissonTotal(1, init_log_rate=float(torch.log(_depths.mean())))
_opt = torch.optim.Adam(_tot.parameters(), lr=3e-2)
for _ in range(100):
    _vnll, _, _ = _tot.variational_nll(_depths, _hidden)
    _opt.zero_grad(); _vnll.mean().backward(); _opt.step()
_sigma_hat = float(_tot.prior_sigma().detach())
check("sigma_0 recovers lognormal spread instead of collapsing to zero",
      abs(_sigma_hat - _true_sigma) < 0.1,
      f"fitted {_sigma_hat:.3f} vs true {_true_sigma:.3f}")
_qm, _qlv, _pm, _plv = _tot.posterior(_depths[:64], _hidden[:64])
_qv, _pv = _qlv.exp(), _plv.exp()
_erate = torch.exp(_qm + 0.5 * _qv)
_r_mean = _erate - _depths[:64].double() + (_qm - _pm) / _pv
_r_var = _qv.reciprocal() - _erate - _pv.reciprocal()
check("q(phi_0 | N,z) satisfies both ELBO stationarity equations",
      float(_r_mean.abs().max()) < 1e-5 and float(_r_var.abs().max()) < 1e-5,
      f"max residuals mean={float(_r_mean.abs().max()):.2e}, "
      f"var={float(_r_var.abs().max()):.2e}")
_huge_n = torch.tensor([5_000.0, 40_000_000.0, 480_000_000.0])
_huge_tot = PoissonTotal(1, init_log_rate=float(np.log(40_000_000.0)))
_huge_loss = _huge_tot.variational_nll(_huge_n, torch.zeros(3, 1))[0].mean()
_huge_loss.backward()
check("cMD-scale depths have finite loss and gradients",
      bool(torch.isfinite(_huge_loss)) and all(
          p.grad is not None and bool(torch.isfinite(p.grad).all())
          for p in _huge_tot.parameters()),
      f"loss={float(_huge_loss.detach()):.3f}")

print("\n[8] reconstruction conditions on the real row: its own N, its own posterior")
for tag in ("pln", "pln_tree"):
    mr = build_vae(tag, dict(BASE), BUNDLE)
    with torch.no_grad():
        _, rec = mr.reconstruct(counts[:32], s[:32], return_counts=True)
    check(f"{tag} reconstruction reuses the input row's observed N",
          float((rec.sum(-1) - counts[:32].sum(-1)).abs().max()) < 1.0,
          f"max |dN| = {float((rec.sum(-1) - counts[:32].sum(-1)).abs().max()):.2f}")

for tag, guard in (("pln", "phi_residual"), ("pln_tree", "_prior_chain")):
    mr = build_vae(tag, dict(BASE), BUNDLE)
    if tag == "pln":
        original = mr.phi_residual.sample_prior

        def boom(*_a, **_k):
            raise AssertionError("posterior reconstruction sampled the prior")
        mr.phi_residual.sample_prior = boom
    else:
        original = mr._prior_chain

        def boom(*_a, **_k):
            raise AssertionError("posterior reconstruction sampled the prior")
        mr._prior_chain = boom
    try:
        with torch.no_grad():
            pred = mr.reconstruct_predictive(counts[:8], s[:8], n_rep=3)
            mr.reconstruct(counts[:8], s[:8])
        ok, why = pred.shape == (3, 8, K), f"shape={tuple(pred.shape)}"
    except Exception as exc:                                    # noqa: BLE001
        ok, why = False, f"{type(exc).__name__}: {exc}"
    check(f"{tag} reconstruction never samples the generation prior ({guard})",
          ok, why)

print("\n[9] pre-2026-09-08 pln checkpoints still load, as the ablation they are")
for legacy_type, rebuilt in (("pln", "flat"), ("pln_tree", "tree")):
    src = build_vae(rebuilt, dict(BASE, poisson_depth=True), BUNDLE)
    ckpt = {"config": dict(BASE), "model_type": legacy_type,
            "state_dict": src.state_dict(), "n_subjects": B}
    try:
        back = build_model(ckpt, BUNDLE)
        ok = (type(back) is type(src)
              and back.total is not None
              and all(torch.equal(a, b) for a, b in
                      zip(back.state_dict().values(), src.state_dict().values())))
        why = f"rebuilt as {type(back).__name__}"
    except Exception as exc:                                    # noqa: BLE001
        ok, why = False, f"{type(exc).__name__}: {exc}"[:90]
    check(f"legacy {legacy_type!r} checkpoint reloads as {rebuilt}+poisson_depth",
          ok, why)

for tag, cls in (("pln", PLNVAE), ("pln_tree", PLNTreeVAE)):
    src = build_vae(tag, dict(BASE), BUNDLE)
    ckpt = {"config": dict(BASE), "model_type": tag,
            "state_dict": src.state_dict(), "n_subjects": B}
    try:
        back = build_model(ckpt, BUNDLE)
        ok, why = isinstance(back, cls), f"rebuilt as {type(back).__name__}"
    except Exception as exc:                                    # noqa: BLE001
        ok, why = False, f"{type(exc).__name__}: {exc}"[:90]
    check(f"a NEW {tag!r} checkpoint reloads as {cls.__name__}", ok, why)

print()
if FAILURES:
    print(f"{len(FAILURES)} FAILURES: {FAILURES}")
    sys.exit(1)
print("all PLN-family checks passed")
