#!/usr/bin/env python
"""Validate the Polya-Gamma Gibbs sampler for LTN (src/treevae/ltn_gibbs.py).

  1  PG draws: sample mean/variance of PG(b, c) against the closed forms,
     b up to 1e5 (parent-node counts at 100,000 reads).
  2  The augmented psi update at ONE node: the (w, psi) chain's psi marginal
     against the exact posterior Binomial(y_l | n, sigmoid(psi)) x N(psi; m, v),
     computed by quadrature, for small / large / zero-count / extreme splits.
  3  Geweke (2004) "getting it right" for the WHOLE sampler (w, psi, mu, Omega,
     tau at fixed lambda) on a 4-leaf tree: the marginal-conditional simulator
     (parameters from the prior, data given them) and the successive-conditional
     simulator (one Gibbs sweep, then data regenerated from the current psi)
     must give the same distribution of every parameter; a wrong conditional
     anywhere shows up as a difference. Prior draws of (Omega, tau) come from
     the same block Gibbs with no data (N = 0, S = 0).
  4  Recovery: data simulated from LTN on the ten-taxon tree (9 nodes) at
     N = 300, 100,000 reads; posterior means and 95% interval coverage of mu
     and Sigma, two chains with R-hat.
  0  psi_to_props agrees with treevae.tree.tree_ratio_to_proportions.

    python experiments/validate_ltn_gibbs.py [--quick]
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
from treevae import ltn_gibbs as G  # noqa: E402

OUT = ROOT / 'outputs/ltn_gibbs_validation'


def pg_moments(b, c):
    if abs(c) < 1e-8:
        return b / 4.0, b / 24.0
    mean = b / (2 * c) * np.tanh(c / 2)
    var = b / (4 * c ** 3) * (np.sinh(c) - c) / np.cosh(c / 2) ** 2
    return mean, var


def check_pg(rng, n=200_000):
    rows = []
    for b in (1, 2, 10, 100, 1e3, 1e4, 1e5):
        for c in (0.0, 0.5, 2.0, 10.0, -3.0):
            x = G.random_polyagamma(np.full(n, b), np.full(n, c), random_state=rng)
            m, v = pg_moments(b, c)
            z_mean = (x.mean() - m) / np.sqrt(v / n)
            rows.append(dict(b=b, c=c, mean=x.mean(), mean_exact=m, var_ratio=x.var() / v, z_mean=z_mean))
    return rows


def exact_posterior(n, yl, m, v):
    grid = np.linspace(m - 12 * np.sqrt(v) - 15, m + 12 * np.sqrt(v) + 15, 400_001)
    logp = yl * -np.logaddexp(0, -grid) + (n - yl) * -np.logaddexp(0, grid) - (grid - m) ** 2 / (2 * v)
    w = np.exp(logp - logp.max()); w /= w.sum()
    mean = (w * grid).sum(); sd = np.sqrt((w * (grid - mean) ** 2).sum())
    cdf = np.cumsum(w)
    q = [grid[np.searchsorted(cdf, a)] for a in (0.025, 0.5, 0.975)]
    return mean, sd, q, grid, cdf


def check_single_node(rng, chains=20_000, steps=200, single_iters=20_000):
    """Stationarity: start `chains` independent chains AT the exact posterior
    (inverse-CDF draws) and run `steps` (w, psi) updates; a correct kernel keeps
    them exactly on it, however slowly one chain mixes. Then one long chain gives
    the integrated autocorrelation time (mixing, not correctness)."""
    rows = []
    for n, yl, m, v in [(50, 10, 0.5, 2.0), (5000, 4800, 0.0, 1.0), (100_000, 0, -2.0, 4.0),
                        (100_000, 99_990, 1.0, 9.0), (1, 1, 0.0, 1.0), (30, 15, 3.0, 0.25)]:
        em, esd, eq, grid, cdf = exact_posterior(n, yl, m, v)
        Y = np.full((chains, 1), float(n)); YL = np.full((chains, 1), float(yl))
        kappa, Om, mu = YL - Y / 2, np.array([[1 / v]]), np.array([m])
        psi = grid[np.minimum(np.searchsorted(cdf, rng.random(chains)), len(grid) - 1)][:, None]
        for _ in range(steps):
            psi = G.draw_psi(kappa, G.draw_pg(Y, psi, rng), Om, mu, rng)
        x = psi[:, 0]
        ks = np.max(np.abs(np.searchsorted(np.sort(x), grid, side='right') / chains - cdf))
        # one long chain for mixing
        p1 = np.array([[em]]); tr = np.empty(single_iters)
        for t in range(single_iters):
            p1 = G.draw_psi(kappa[:1], G.draw_pg(Y[:1], p1, rng), Om, mu, rng); tr[t] = p1[0, 0]
        tr = tr - tr.mean(); ac = np.correlate(tr, tr, 'full')[len(tr) - 1:] / (tr.var() * len(tr))
        cut = np.argmax(ac < 0.05) if (ac < 0.05).any() else len(ac)
        iat = 1 + 2 * ac[1:cut].sum()
        rows.append(dict(n=n, y_left=yl, prior_mean=m, prior_var=v, exact_mean=em, gibbs_mean=x.mean(),
                         z_mean=(x.mean() - em) / (esd / np.sqrt(chains)), exact_sd=esd, gibbs_sd=x.std(),
                         ks=ks, ks_crit_1pct=1.63 / np.sqrt(chains),
                         exact_q=eq, gibbs_q=list(np.quantile(x, [0.025, 0.5, 0.975])),
                         autocorr_time=float(iat)))
    return rows


def tree4():
    """4 leaves ((0,1),(2,3)): root, (0,1), (2,3); left children first."""
    parent = np.array([[1, 1, 1, 1], [1, 1, 0, 0], [0, 0, 1, 1]], float)
    left = np.array([[1, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0]], float)
    return left, parent


def simulate_counts(psi, depth, left, parent, rng):
    props = G.psi_to_props(psi, left, parent)
    return np.stack([rng.multinomial(depth, q) for q in props])


def stats(mu, Om, psi):
    """Bounded or finite-moment statistics only: under the graphical-lasso prior
    Sigma's diagonal has infinite mean (omega_jj has positive density at 0), so
    E[psi^2] is infinite and its sample mean never settles."""
    p = len(mu); iu = np.triu_indices(p, 1)
    return np.concatenate([mu, mu ** 2, np.log(np.diag(Om)), np.arctan(10 * Om[iu]), (Om[iu] > 0).astype(float),
                           np.arctan(psi[0]), (np.abs(psi[0]) < 2).astype(float)])


def stat_names(p):
    iu = np.triu_indices(p, 1)
    return ([f'mu{j}' for j in range(p)] + [f'mu{j}^2' for j in range(p)] + [f'log omega{j}{j}' for j in range(p)]
            + [f'atan(10 omega{a}{b})' for a, b in zip(*iu)] + [f'P(omega{a}{b}>0)' for a, b in zip(*iu)]
            + [f'atan(psi0_{j})' for j in range(p)] + [f'P(|psi0_{j}|<2)' for j in range(p)])


def batch_se(x, nb=100):
    x = x[: len(x) // nb * nb].reshape(nb, -1, x.shape[-1]).mean(1)
    return x.std(0, ddof=1) / np.sqrt(nb)


def check_geweke(rng, T=300_000, N=5, depth=30, lam=10.0, thin_prior=10):
    left, parent = tree4(); p = 3
    # marginal-conditional: (Omega, tau) prior by the no-data block Gibbs, mu exact, then data
    Om = np.eye(p); tau = G.draw_tau(Om, lam, rng); marg = []
    for t in range(T * thin_prior // thin_prior * 1):
        for _ in range(thin_prior):
            Om = G.draw_omega(np.zeros((p, p)), 0, Om, tau, lam, rng); tau = G.draw_tau(Om, lam, rng)
        mu = rng.normal(0, np.sqrt(G.MU_PRIOR_VAR), p)
        psi = rng.multivariate_normal(mu, np.linalg.inv(Om), size=N)
        marg.append(stats(mu, Om, psi))
        if len(marg) >= T // 3:
            break
    marg = np.asarray(marg)
    # successive-conditional: sweep given y, then y given current psi
    s = G.LTNGibbs(lam=lam, seed=int(rng.integers(1 << 31)))
    Om0 = np.eye(p); mu0 = np.zeros(p); psi0 = rng.multivariate_normal(mu0, np.linalg.inv(Om0), size=N)
    y = simulate_counts(psi0, depth, left, parent, rng)
    Y, YL = G.node_counts(y, left, parent)
    s.init(Y, YL); s.Omega, s.mu, s.psi, s.tau = Om0, mu0, psi0, G.draw_tau(Om0, lam, s.rng)
    succ = []
    for t in range(T):
        y = simulate_counts(s.psi, depth, left, parent, rng)
        s.Y, s.YL = G.node_counts(y, left, parent); s.kappa = s.YL - s.Y / 2
        s.step()
        succ.append(stats(s.mu, s.Omega, s.psi))
    succ = np.asarray(succ)[T // 20:]
    names = stat_names(p); rows = []
    se_m, se_s = batch_se(marg), batch_se(succ)
    for j, nm in enumerate(names):
        z = (succ[:, j].mean() - marg[:, j].mean()) / np.sqrt(se_m[j] ** 2 + se_s[j] ** 2)
        rows.append(dict(stat=nm, prior_side=marg[:, j].mean(), gibbs_side=succ[:, j].mean(), z=z))
    return rows


def check_geweke_part(rng, mode, T=400_000, N=5, depth=30, lam=10.0, thin_prior=10):
    """Geweke on one block of the sampler, to localize a discrepancy.
    mode='omega': mu = 0 fixed, psi observed directly (no counts): tests Wang's
                  block update of (Omega, tau) | psi.
    mode='psi':   Omega fixed: tests the PG / psi / mu updates with counts."""
    left, parent = tree4(); p = 3
    Om_fix = np.array([[1.0, 0.3, 0.0], [0.3, 1.0, -0.2], [0.0, -0.2, 1.0]])
    marg, succ = [], []
    if mode == 'omega':
        Om = np.eye(p); tau = G.draw_tau(Om, lam, rng)
        for _ in range(T // 2):
            for _ in range(thin_prior):
                Om = G.draw_omega(np.zeros((p, p)), 0, Om, tau, lam, rng); tau = G.draw_tau(Om, lam, rng)
            psi = rng.multivariate_normal(np.zeros(p), np.linalg.inv(Om), size=N)
            marg.append(stats(np.zeros(p), Om, psi))
        Om = np.eye(p); tau = G.draw_tau(Om, lam, rng)
        for _ in range(T):
            psi = rng.multivariate_normal(np.zeros(p), np.linalg.inv(Om), size=N)
            Om = G.draw_omega(psi.T @ psi, N, Om, tau, lam, rng); tau = G.draw_tau(Om, lam, rng)
            succ.append(stats(np.zeros(p), Om, psi))
    else:
        cov = np.linalg.inv(Om_fix)
        for _ in range(T // 2):
            mu = rng.normal(0, np.sqrt(G.MU_PRIOR_VAR), p)
            marg.append(stats(mu, Om_fix, rng.multivariate_normal(mu, cov, size=N)))
        mu = np.zeros(p); psi = rng.multivariate_normal(mu, cov, size=N)
        for _ in range(T):
            y = simulate_counts(psi, depth, left, parent, rng)
            Y, YL = G.node_counts(y, left, parent)
            psi = G.draw_psi(YL - Y / 2, G.draw_pg(Y, psi, rng), Om_fix, mu, rng)
            mu = G.draw_mu(psi, Om_fix, rng)
            succ.append(stats(mu, Om_fix, psi))
    marg, succ = np.asarray(marg), np.asarray(succ)[T // 20:]
    names = stat_names(p); se_m, se_s = batch_se(marg), batch_se(succ); rows = []
    for j, nm in enumerate(names):
        if marg[:, j].std() == 0 and succ[:, j].std() == 0:
            continue
        z = (succ[:, j].mean() - marg[:, j].mean()) / np.sqrt(se_m[j] ** 2 + se_s[j] ** 2)
        rows.append(dict(stat=nm, prior_side=marg[:, j].mean(), gibbs_side=succ[:, j].mean(), z=z))
    return rows


def rhat(chains):
    """Split-free Gelman-Rubin over the first axis (chains, draws, ...)."""
    c = np.asarray(chains); n = c.shape[1]
    W = c.var(1, ddof=1).mean(0); B = n * c.mean(1).var(0, ddof=1)
    return np.sqrt(((n - 1) / n * W + B / n) / W)


def check_recovery(rng, N=300, depth=100_000, iters=4000, burn=1000, thin=3, lam=10.0):
    bundle_masks = ROOT / 'outputs/ltn_gibbs_validation/present10_masks.npz'
    if bundle_masks.exists():
        z = np.load(bundle_masks); left, parent = z['left'], z['parent']
    else:
        sys.path.insert(0, str(ROOT / 'experiments'))
        from treevae.loader import load_bundle
        b = load_bundle(json.loads((ROOT / 'configs/treevae/present10/s0__present10_ltn.json').read_text()), ROOT)
        left, parent = b['left_mask'].numpy(), b['parent_mask'].numpy()
        Y0, YL0 = G.node_counts(b['dataset'].counts.numpy(), left, parent)
        np.savez(bundle_masks, left=left, parent=parent, mu_emp=G.init_psi(Y0, YL0).mean(0))
        z = np.load(bundle_masks)
    p = left.shape[0]
    mu_true = z['mu_emp']
    Om_true = np.eye(p) * 1.5
    for k in range(p - 1):
        Om_true[k, k + 1] = Om_true[k + 1, k] = 0.5
    Sig_true = np.linalg.inv(Om_true)
    psi = rng.multivariate_normal(mu_true, Sig_true, size=N)
    Y, YL = G.node_counts(simulate_counts(psi, depth, left, parent, rng), left, parent)
    chains = [G.LTNGibbs(lam=lam, seed=11 + c).run(Y, YL, iters, burn, thin) for c in range(2)]
    mu_d = np.stack([c['mu'] for c in chains]); Sig_d = np.stack([np.linalg.inv(c['Omega']) for c in chains])
    allmu = mu_d.reshape(-1, p); allS = Sig_d.reshape(-1, p, p); allO = np.concatenate([c['Omega'] for c in chains])
    lo, hi = np.quantile(allmu, [0.025, 0.975], axis=0)
    slo, shi = np.quantile(allS, [0.025, 0.975], axis=0)
    iu = np.triu_indices(p)
    S_hat = allS.mean(0); O_hat = allO.mean(0)
    return dict(p=p, N=N, depth=depth, lam=lam, iters=iters, burn=burn,
                mu_coverage=float(((mu_true >= lo) & (mu_true <= hi)).mean()),
                mu_max_abs_err=float(np.abs(allmu.mean(0) - mu_true).max()),
                mu_mean_post_sd=float(allmu.std(0).mean()),
                sigma_coverage=float(((Sig_true >= slo) & (Sig_true <= shi))[iu].mean()),
                sigma_rel_frobenius_err=float(np.linalg.norm(S_hat - Sig_true) / np.linalg.norm(Sig_true)),
                omega_rel_frobenius_err=float(np.linalg.norm(O_hat - Om_true) / np.linalg.norm(Om_true)),
                rhat_mu_max=float(rhat(mu_d).max()), rhat_sigma_diag_max=float(rhat(np.diagonal(Sig_d, axis1=2, axis2=3)).max()))


def check_props(rng):
    sys.path.insert(0, str(ROOT / 'src'))
    import torch
    from treevae.tree import tree_ratio_to_proportions
    left, parent = tree4()
    psi = rng.normal(0, 2, (50, 3))
    a = G.psi_to_props(psi, left, parent)
    try:
        b = tree_ratio_to_proportions(torch.as_tensor(psi), torch.as_tensor(left), torch.as_tensor(parent)).numpy()
    except TypeError:
        b = tree_ratio_to_proportions(torch.as_tensor(psi), torch.as_tensor(left), torch.as_tensor(parent), None).numpy()
    return float(np.abs(a - b).max())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--quick', action='store_true')
    ap.add_argument('--only', default='0,1,2,3,4')
    ap.add_argument('--geweke-T', type=int, default=300_000)
    a = ap.parse_args(); OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261110); res = {}
    only = set(a.only.split(','))
    if '0' in only:
        res['props_max_abs_diff'] = check_props(rng); print('0 props max |diff|', res['props_max_abs_diff'], flush=True)
    if '1' in only:
        t = time.time(); res['pg'] = check_pg(rng, 50_000 if a.quick else 200_000)
        print(f"1 PG moments: max |z| of mean {max(abs(r['z_mean']) for r in res['pg']):.2f}, "
              f"variance ratio range {min(r['var_ratio'] for r in res['pg']):.3f}-{max(r['var_ratio'] for r in res['pg']):.3f} "
              f"({time.time()-t:.0f}s)", flush=True)
    if '2' in only:
        t = time.time(); res['single_node'] = check_single_node(rng)
        for r in res['single_node']:
            print(f"2 n={r['n']} y_l={r['y_left']}: exact mean {r['exact_mean']:.4f} sd {r['exact_sd']:.4f} | "
                  f"Gibbs mean {r['gibbs_mean']:.4f} sd {r['gibbs_sd']:.4f} (z {r['z_mean']:+.2f}) "
                  f"KS {r['ks']:.4f} (1% crit {r['ks_crit_1pct']:.4f}) | one-chain autocorr time {r['autocorr_time']:.0f}",
                  flush=True)
        print(f'  ({time.time()-t:.0f}s)')
    if '3' in only:
        t = time.time(); res['geweke'] = check_geweke(rng, T=30_000 if a.quick else a.geweke_T)
        zs = np.array([r['z'] for r in res['geweke']])
        print(f"3 Geweke: {len(zs)} statistics, max |z| {np.abs(zs).max():.2f}, share |z|>2 {np.mean(np.abs(zs) > 2):.2f} "
              f"({time.time()-t:.0f}s)", flush=True)
        for r in res['geweke']:
            print(f"  {r['stat']:<14} prior {r['prior_side']:+.4f}  Gibbs {r['gibbs_side']:+.4f}  z {r['z']:+.2f}")
    for mode in ('omega', 'psi'):
        if f'3{mode}' in only:
            t = time.time(); res[f'geweke_{mode}'] = check_geweke_part(rng, mode)
            zs = np.array([r['z'] for r in res[f'geweke_{mode}']])
            print(f"3{mode} Geweke ({mode} block only): {len(zs)} statistics, max |z| {np.abs(zs).max():.2f}, "
                  f"share |z|>2 {np.mean(np.abs(zs) > 2):.2f} ({time.time()-t:.0f}s)", flush=True)
            for r in res[f'geweke_{mode}']:
                print(f"  {r['stat']:<18} prior {r['prior_side']:+.4f}  Gibbs {r['gibbs_side']:+.4f}  z {r['z']:+.2f}")
    if '4' in only:
        t = time.time(); res['recovery'] = check_recovery(rng, iters=1500 if a.quick else 4000, burn=500 if a.quick else 1000)
        print('4 recovery', json.dumps(res['recovery'], indent=1), f'({time.time()-t:.0f}s)', flush=True)
    (OUT / ('validation_quick.json' if a.quick else f"validation_{a.only.replace(',', '')}.json")).write_text(json.dumps(res, indent=1, default=float) + '\n')


if __name__ == '__main__':
    main()
