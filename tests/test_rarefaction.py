"""Per-row rarefaction: the depth axis PLN and PLN-Tree can actually take.

A FIXED count_depth makes N a point mass, which is a legitimate design choice
for the families that CONDITION on N and a degenerate target for the two that
MODEL it -- ``gen_sec331_configs.cell()`` refuses that combination, which is why
the 140-cell root-count sweep is DM/DTM/LN/LTN only. Rarefaction scales each
row's own depth instead, so the depth distribution moves down while keeping its
shape.

What is pinned here: the identity at frac=1, that the coefficient of variation
survives (the property that makes N still over-dispersed), the floor, the
refusals, and that both PLN classes train and generate on a rarefied bundle.

Plain script: non-zero exit on failure.
"""
import sys
import traceback

sys.path.insert(0, "src")
sys.path.insert(0, "experiments")

import torch

from treevae.pln import PLNTreeVAE, PLNVAE
from treevae.tree import rarefy_depth, sample_counts

failures = []


def check(name, fn):
    try:
        fn()
        print(f"  ok   {name}")
    except Exception:
        failures.append(name)
        print(f"  FAIL {name}")
        traceback.print_exc()


torch.manual_seed(0)
# A depth vector with cMD-like heterogeneity: log-normal over three decades.
DEPTH = (10 ** (6.5 + 0.4 * torch.randn(2000))).clamp_min(1e4)

# [1] frac=1 is the exact identity ────────────────────────────────────────────
print("[1] frac=1.0 is the identity")


def identity():
    out = rarefy_depth(DEPTH, 1.0)
    assert out is DEPTH or torch.equal(out, DEPTH), "frac=1.0 altered the depths"


check("identity at frac=1", identity)

# [2] the depth distribution scales but keeps its shape ───────────────────────
print("[2] median scales, CV is preserved")


def shape_preserved():
    cv0 = float(DEPTH.std() / DEPTH.mean())
    for frac in (0.5, 0.1, 0.01, 0.001):
        out = rarefy_depth(DEPTH, frac, floor=10)
        ratio = float(out.median() / DEPTH.median())
        assert abs(ratio - frac) / frac < 0.01, \
            f"frac={frac}: median ratio {ratio:.5f}"
        cv = float(out.std() / out.mean())
        assert abs(cv - cv0) / cv0 < 0.01, \
            f"frac={frac}: CV {cv:.4f} vs {cv0:.4f} -- heterogeneity lost"
        assert (out >= 10).all(), "a row fell below the floor"


check("scaling and CV", shape_preserved)

# [3] the floor catches rows that would rarefy to nothing ─────────────────────
print("[3] floor")


def floor_applies():
    shallow = torch.tensor([50.0, 100.0, 1e6])
    out = rarefy_depth(shallow, 0.01, floor=10)
    # 50*0.01 = 0.5 and 100*0.01 = 1 both floor; 1e6*0.01 = 1e4 does not.
    assert out[0] == 10 and out[1] == 10, f"floor not applied: {out}"
    assert out[2] == 10_000, f"deep row disturbed: {out}"
    assert (out > 0).all(), "a row rarefied to zero depth"


check("floor", floor_applies)

# [4] a rarefied depth still produces valid counts ────────────────────────────
print("[4] counts at a rarefied depth")


def counts_valid():
    props = torch.distributions.Dirichlet(torch.ones(20)).sample((64,))
    d = rarefy_depth(DEPTH[:64], 0.001, floor=10)
    counts = sample_counts(props, depth=d)
    assert torch.isfinite(counts).all() and (counts >= 0).all(), "bad counts"
    got = counts.sum(-1)
    assert torch.allclose(got, d, rtol=1e-3, atol=2.0), \
        f"row sums do not match the requested depth: {got[:3]} vs {d[:3]}"


check("sample_counts at a rarefied depth", counts_valid)

# [4b] the smooth floor: frac*R for deep rows, lifted shallow rows, never > R ──
print("[4b] smooth floor (soft_floor / soft_power)")


def soft_floor_shape():
    d = torch.tensor([323_321.0, 6_350_000.0, 40_000_000.0, 400_000_000.0, 9_000.0])
    out = rarefy_depth(d, 0.001, 1, soft_floor=10_000, soft_power=4)
    hard = torch.floor(d * 0.001)
    assert out[4] == 9_000, f"a row shallower than the floor must keep its own depth: {out[4]}"
    assert out[0] >= 9_999, f"323k-read row not lifted to the floor: {out[0]}"
    assert abs(out[2] - hard[2]) / hard[2] < 2e-3, f"median-depth row moved: {out[2]} vs {hard[2]}"
    assert abs(out[3] - hard[3]) / hard[3] < 1e-6, f"deep row moved: {out[3]} vs {hard[3]}"
    assert (out <= d).all(), "smooth floor exceeded a row's own depth"
    grid = torch.logspace(5.5, 8.7, 400)
    g = rarefy_depth(grid, 0.001, 1, soft_floor=10_000, soft_power=4)
    assert (g[1:] >= g[:-1]).all(), "smooth floor is not monotone in R"
    assert torch.equal(rarefy_depth(d, 1.0, 1, soft_floor=10_000), d), "frac=1 must stay the identity"


check("soft floor: deep rows unchanged, shallow rows lifted, monotone, <= R", soft_floor_shape)

# [5] out-of-range fractions are rejected ─────────────────────────────────────
print("[5] range check")


def range_check():
    for bad in (0.0, -0.1, 1.5):
        try:
            rarefy_depth(DEPTH, bad)
        except ValueError:
            continue
        raise AssertionError(f"rarefy_frac={bad} was accepted")


check("frac range", range_check)

# [6] both PLN classes train and generate on rarefied counts ─────────────────
print("[6] the PLN class on a rarefied cohort")


def pln_families():
    K, NB, B = 8, 3, 24
    left = torch.zeros(K - 1, K)
    parent = torch.zeros(K - 1, K)
    for i in range(K - 1):
        left[i, i] = 1.0
        parent[i, i:] = 1.0
    props = torch.distributions.Dirichlet(torch.ones(K)).sample((B,))
    d = rarefy_depth((10 ** (5 + 0.4 * torch.randn(B))).clamp_min(1e3), 0.01)
    counts = sample_counts(props, depth=d)
    s = torch.randint(0, NB, (B,))
    # A real-depth model needs the bundle's per-batch depth pool for generation,
    # and _init_common refuses count_depth="n_reads" without one. Build it the
    # way data.build_dataset does, from the rarefied depths.
    pool = torch.zeros(NB, B)
    pool_n = torch.zeros(NB, dtype=torch.long)
    for b in range(NB):
        vals = d[s == b]
        pool[b, :len(vals)] = vals
        pool_n[b] = len(vals)
    base = dict(K=K, n_batches=NB, latent_dim=4, hidden=16, n_layers=1,
                count_depth="n_reads", batch_depth_pool=pool,
                batch_depth_pool_n=pool_n)
    for cls, kw in ((PLNVAE, {}),
                    (PLNTreeVAE, dict(n_nodes=K - 1, left_mask=left,
                                      parent_mask=parent))):
        m = cls(**base, **kw)
        out = m.elbo(counts, s, n_train=B)
        loss = out[0] if isinstance(out, tuple) else out
        loss.backward()
        assert torch.isfinite(loss), f"{cls.__name__}: non-finite loss"
        with torch.no_grad():
            gen = m.generate(1, 8)
        gen = gen[0] if isinstance(gen, tuple) else gen
        assert torch.isfinite(gen).all(), f"{cls.__name__}: generate not finite"

        # The root-count ablation also replaces the model-drawn total with a
        # per-batch Poisson draw. Exercise that path explicitly: it is used by
        # Npoisrate scoring, not by training or the empirical-depth model above.
        m_poisson = cls(**base, depth_gen="poisson", **kw)
        with torch.no_grad():
            gen_poisson = m_poisson.generate(1, 8)
        gen_poisson = gen_poisson[0] if isinstance(gen_poisson, tuple) else gen_poisson
        assert torch.isfinite(gen_poisson).all(), \
            f"{cls.__name__}: Poisson-depth generate not finite"


check("PLN / PLN-Tree", pln_families)

# [7] the config generator refuses the meaningless combinations ───────────────
print("[7] config-level guards")


def config_guards():
    from gen_sec331_configs import cell, rarefy_matrix, root_depth_matrix
    # rarefaction needs a real per-row depth to scale
    try:
        cell("combined4", "pln", count_depth=100_000, rarefy_frac=0.01)
    except ValueError:
        pass
    else:
        raise AssertionError("rarefy_frac on a fixed depth was accepted")
    # and the pre-existing refusal of a FIXED depth for the PLN class stands
    try:
        cell("combined4", "pln", count_depth=100_000)
    except ValueError:
        pass
    else:
        raise AssertionError("fixed count_depth for pln was accepted")
    # the legitimate cell is accepted and carries the key
    cfg = cell("combined4", "pln", count_depth="n_reads", rarefy_frac=0.01,
               tag_extra="raref1pct")
    payload = cfg[1] if isinstance(cfg, tuple) else cfg
    assert payload["rarefy_frac"] == 0.01, "rarefy_frac did not reach the config"
    assert payload["count_depth"] == "n_reads", "real depth lost"

    # The main sweep overrides cMD to a fixed 100k, but the depth stages must
    # bypass that override and retain all five cohorts.
    root = root_depth_matrix()
    assert len(root) == 180, f"root-depth grid has {len(root)} cells, expected 180"
    for name, cfg in root:
        derived = name.endswith(("Nreal", "Npoisrate", "Npoisroot"))
        if name.startswith("hmc_qc_"):
            if derived:
                assert cfg["count_depth"] == "observed"
                assert "rarefy_frac" not in cfg
        elif derived:
            assert cfg["count_depth"] == "n_reads"
            assert cfg["rarefy_frac"] == 0.001
            assert cfg["min_rarefied_depth"] == 1
        else:
            assert "rarefy_frac" not in cfg

    raref = rarefy_matrix()
    assert len(raref) == 40, \
        f"PLN rarefaction grid has {len(raref)} cells, expected 40"
    assert sum(name.startswith("hmc_qc_") for name, _ in raref) == 8
    assert all(isinstance(cfg["count_depth"], str) for _, cfg in raref)


check("cell() guards", config_guards)

print()
if failures:
    print(f"FAILED: {len(failures)} case(s): {failures}")
    sys.exit(1)
print("all rarefaction checks passed")
