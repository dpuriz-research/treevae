#!/usr/bin/env python
"""FiLMUZ's learned projection W_u: it exists, it starts as the identity, and a
checkpoint trained before it still reloads.

    eps_n = gamma(s) * LayerNorm(W_u u_n) + beta(s),   z_n = z_base + eps_n

The projection feeds the FiLM path ONLY, so z = u + eps still holds.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import torch  # noqa: E402

import preflight_sec331 as pf  # noqa: E402
from components import FiLMUZ  # noqa: E402
from treevae.loader import _uz_flags_from_state_dict, build_model, build_vae  # noqa: E402

fail = 0


def check(name, ok, detail=""):
    global fail
    print(f"[{'ok ' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        fail += 1


L, NS = 8, 4
torch.manual_seed(0)
u = torch.randn(16, L)
s = torch.randint(0, NS, (16,))

# [1] the projection exists by default and is identity-initialised, so at step 0
#     it reproduces the old (no-projection) module exactly.
new = FiLMUZ(L=L, n_samples=NS, L_u=L)
old = FiLMUZ(L=L, n_samples=NS, L_u=L, u_proj=False)
check("[1] u_proj built by default", hasattr(new, "u_proj") and new.use_u_proj)
check("[1] u_proj absent when disabled", not hasattr(old, "u_proj"))
zb_n, eps_n = new(u, s)
zb_o, eps_o = old(u, s)
check("[1] identity init reproduces the old eps",
      bool(torch.allclose(eps_n, eps_o, atol=1e-6)),
      f"max|d|={float((eps_n - eps_o).abs().max()):.2e}")

# [2] z_base is UNTOUCHED -- the projection must not break z = u + eps.
check("[2] z_base is still u", bool(torch.equal(zb_n, u)))
check("[2] z_base identical either way", bool(torch.equal(zb_n, zb_o)))

# [3] the projection is a real, trainable degree of freedom -- but note WHICH
#     one. LayerNorm is scale-invariant, so LN(c*W u) == LN(W u): multiplying
#     W_u by a scalar lands in LayerNorm's null space and changes nothing.
#     W_u therefore matters only through how it MIXES the latent coordinates,
#     never through its overall magnitude. Perturb with a random matrix.
check("[3] u_proj requires grad", new.u_proj.weight.requires_grad)
with torch.no_grad():
    scaled = FiLMUZ(L=L, n_samples=NS, L_u=L)
    scaled.load_state_dict(new.state_dict())
    scaled.u_proj.weight.mul_(3.0)
d_scale = float((scaled(u, s)[1] - new(u, s)[1]).abs().max())
check("[3] scaling W_u is a no-op (LayerNorm scale-invariance)", d_scale < 1e-4,
      f"max|d|={d_scale:.2e}")
with torch.no_grad():
    mixed = FiLMUZ(L=L, n_samples=NS, L_u=L)
    mixed.load_state_dict(new.state_dict())
    mixed.u_proj.weight.add_(torch.randn(L, L) * 0.5)
d_mix = float((mixed(u, s)[1] - new(u, s)[1]).abs().max())
check("[3] mixing the coordinates DOES move eps", d_mix > 1e-3,
      f"max|d|={d_mix:.3e}")

# [4] a checkpoint WITHOUT u_proj.* still reloads -- the 255 film configs
#     already on disk were all trained before this existed.
bundle = pf.synthetic_bundle(K=12, n_batches=3, n_rows=32)
cfg = dict(model="tree", latent_dim=4, hidden=16, n_layers=1, count_depth=1000,
           zero_inflated=False, uz_type="film", loss_mode="elbo",
           psi_cov="lowrank")
legacy_cfg = dict(cfg, uz_kwargs={"u_proj": False})
legacy = build_vae("tree", legacy_cfg, bundle)
sd = legacy.state_dict()
check("[4] a legacy film checkpoint has no u_proj weights",
      not any(k.endswith("u_proj.weight") for k in sd))

resolved = _uz_flags_from_state_dict(dict(cfg), sd)
check("[4] the detector infers u_proj=False",
      resolved.get("uz_kwargs", {}).get("u_proj") is False)

ckpt = {"config": cfg, "model_type": "tree", "state_dict": sd, "n_subjects": 0}
try:
    build_model(ckpt, bundle, device="cpu")
    ok, why = True, ""
except Exception as e:
    ok, why = False, f"{type(e).__name__}: {str(e)[:70]}"
check("[4] build_model reloads it", ok, why)

# [5] a NEW checkpoint (with the projection) also reloads
fresh = build_vae("tree", cfg, bundle)
sd2 = fresh.state_dict()
check("[5] a new film checkpoint has u_proj weights",
      any(k.endswith("u_proj.weight") for k in sd2))
ckpt2 = {"config": cfg, "model_type": "tree", "state_dict": sd2, "n_subjects": 0}
try:
    build_model(ckpt2, bundle, device="cpu"); ok, why = True, ""
except Exception as e:
    ok, why = False, f"{type(e).__name__}: {str(e)[:70]}"
check("[5] build_model reloads it", ok, why)

# [6] an EXPLICIT config wins over the state-dict inference
explicit = _uz_flags_from_state_dict(dict(cfg, uz_kwargs={"u_proj": True}), sd)
check("[6] explicit uz_kwargs is not overridden",
      explicit["uz_kwargs"]["u_proj"] is True)

# [7] non-film conditioners are untouched
for uz in ("linear", "mlp", "xattn1", "mhattn"):
    c = dict(cfg, uz_type=uz)
    check(f"[7] {uz} passes through unchanged",
          _uz_flags_from_state_dict(dict(c), {}) == c)

print("\nFAILED" if fail else "\nALL PASS")
sys.exit(1 if fail else 0)
