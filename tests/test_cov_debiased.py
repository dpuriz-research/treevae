#!/usr/bin/env python
"""experiments/cov_debiased.py: the debiased covariance distance.

[1] the closed form equals the brute-force U-statistic for sigma_jk^2
[2] two independent samples of ONE distribution: mean distance ~ 0 (the plug-in
    is clearly positive), for the off-diagonal and the diagonal part
[3] a difference in DEPENDENCE alone (same marginals, columns shuffled) is
    detected by the off-diagonal part, and the diagonal part stays ~ 0
[4] each pair is counted once: full = diag + 2 off, vech = diag + off, and the
    off part is half the sum over j != k
[5] zero-covariance generator scores rel_off ~ 1; identical generator ~ 0
"""
import itertools
import sys

sys.path.insert(0, "src")
sys.path.insert(0, "experiments")
import numpy as np

import cov_debiased as cd

fail = 0


def check(name, ok, detail=""):
    global fail
    print(f"[{'ok ' if ok else 'FAIL'}] {name} {detail}")
    fail += not ok


rng = np.random.default_rng(0)

# [1]
for n in (5, 8):
    X = rng.gamma(0.5, size=(n, 4)) * rng.normal(size=(n, 1))
    U, _ = cd.u_and_s(X)
    ok = True
    for j, k in ((0, 1), (2, 3), (1, 1)):
        vals = [(X[a, j] - X[b, j]) * (X[a, k] - X[b, k]) * (X[c, j] - X[e, j]) * (X[c, k] - X[e, k]) / 4
                for a, b, c, e in itertools.permutations(range(n), 4)]
        ok &= bool(np.isclose(U[j, k], np.mean(vals)))
    check(f"[1] closed form = brute-force U-statistic, n={n}", ok)

# [2]
K, L = 12, rng.normal(size=(12, 12)) / 3
draw = lambda n: rng.standard_t(5, size=(n, K)) @ L
d_off, d_diag, p_off = [], [], []
for _ in range(300):
    X, Y = draw(30), draw(80)
    t, p = cd.debiased_terms(X, Y), cd.plugin_terms(X, Y)
    d_off.append(t["d2_off"] / t["n2_off"]); d_diag.append(t["d2_diag"] / t["n2_diag"])
    p_off.append(p["d2_off"] / p["n2_off"])
se = lambda v: np.std(v) / np.sqrt(len(v))
check("[2] same distribution: debiased off ~ 0", abs(np.mean(d_off)) < 3 * se(d_off),
      f"(mean {np.mean(d_off):.4f} +- {se(d_off):.4f}; plug-in {np.mean(p_off):.3f})")
check("[2] same distribution: debiased diag ~ 0", abs(np.mean(d_diag)) < 3 * se(d_diag),
      f"(mean {np.mean(d_diag):.4f} +- {se(d_diag):.4f})")

# [3]
off_dep, diag_dep = [], []
for _ in range(100):
    X, Y = draw(60), draw(60)
    Y = np.stack([rng.permutation(Y[:, k]) for k in range(K)], 1)
    t = cd.debiased_terms(X, Y)
    off_dep.append(t["d2_off"] / t["n2_off"]); diag_dep.append(t["d2_diag"] / t["n2_diag"])
check("[3] shuffled columns: off part detects it", np.mean(off_dep) > 0.8,
      f"(rel off {np.mean(off_dep):.3f})")
check("[3] shuffled columns: diag part does not", abs(np.mean(diag_dep)) < 3 * se(diag_dep) + 0.02,
      f"(rel diag {np.mean(diag_dep):.4f})")

# [4]
X, Y = draw(40), draw(50)
t = cd.debiased_terms(X, Y)
UX, SX = cd.u_and_s(X); UY, SY = cd.u_and_s(Y)
E = UX + UY - 2 * SX * SY
both = E.sum() - np.trace(E)
check("[4] pairs counted once", np.isclose(t["d2_off"], both / 2)
      and np.isclose(t["d2_full"], t["d2_diag"] + 2 * t["d2_off"])
      and np.isclose(t["d2_vech"], t["d2_diag"] + t["d2_off"]))

# [5]
X = draw(400)
Z = np.stack([rng.permutation(draw(400)[:, k]) for k in range(K)], 1)
rows = [{**{f"x_{k}": v for k, v in cd.debiased_terms(X, Z).items()}}]
check("[5] zero-covariance generator: rel off ~ 1", abs(cd.aggregate(rows, "x_")["x_rel_off"] - 1) < 0.15,
      f"({cd.aggregate(rows, 'x_')['x_rel_off']:.3f})")

print("ALL OK" if not fail else f"{fail} FAILED")
sys.exit(1 if fail else 0)
