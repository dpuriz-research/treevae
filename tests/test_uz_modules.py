"""The u->z covariate conditioners must not be degenerate.

The project default is cross-attention (`xattn1` / `mhattn`), so the residual
eps = z - z_base has to be a genuine function of BOTH the latent u and the
covariate s.  The original single-context-token implementation was not: softmax
over one key is identically 1, so every query received the same value vector and
eps collapsed to a plain additive per-covariate embedding (std(eps) across u was
exactly 0).  These checks pin that down.

`linear` (LightweightUZ) is additive-by-design and `film`/`mlp`/`attention` are
covered for their own contracts, so only the attention family is required to be
u-dependent.
"""
import sys

sys.path.insert(0, "src")
import torch

from components import make_uz

ATTENTION_UZ = ("xattn1", "mhattn", "attention")
ALL_UZ = ("xattn1", "mhattn", "attention", "film", "linear", "mlp")

ok = []


def check(name, cond, detail=""):
    ok.append(bool(cond))
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  — {detail}" if detail else ""))


torch.manual_seed(0)
L, L_u, NS, B = 8, 8, 5, 128
u = torch.randn(B, L_u)
s_fixed = torch.full((B,), 2, dtype=torch.long)

print("\n[1] eps must vary with u at a FIXED covariate level (attention family)")
for t in ATTENTION_UZ:
    m = make_uz(t, L=L, n_samples=NS, L_u=L_u)
    with torch.no_grad():
        _, eps = m(u, s_fixed)
    sd = float(eps.std(0).mean())
    check(f"{t}: eps depends on u", sd > 1e-4, f"std(eps | s) = {sd:.3e}")

print("\n[2] eps must vary with the covariate at a FIXED u (all conditioners)")
print("    NB `film` (gamma=1, beta=0) and `mlp` (zero-init output) are deliberately")
print("    WARM-STARTED to eps=0/covariate-independent, so every conditioner is given")
print("    a small random perturbation first — the test is that covariate dependence")
print("    is REACHABLE, not that it exists at initialisation.")
u1 = torch.randn(1, L_u).expand(NS, L_u).contiguous()
levels = torch.arange(NS)
for t in ALL_UZ:
    m = make_uz(t, L=L, n_samples=NS, L_u=L_u)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 0.1)
        _, eps = m(u1, levels)
    sd = float(eps.std(0).mean())
    check(f"{t}: eps depends on the covariate", sd > 1e-4, f"std(eps | u) = {sd:.3e}")

print("\n[3] a single context token is rejected outright (the degenerate case)")
for t, cls_name in (("xattn1", "StandardCrossAttnUZ"), ("mhattn", "MHAttnUZ")):
    import components
    cls = getattr(components, cls_name)
    try:
        cls(L=L, n_samples=NS, L_u=L_u, n_ctx=1)
        check(f"{cls_name}(n_ctx=1) raises", False, "constructed without error")
    except ValueError:
        check(f"{cls_name}(n_ctx=1) raises ValueError", True)

print("\n[4] attention weights are a non-degenerate distribution over the context")
import torch.nn.functional as F
from components import StandardCrossAttnUZ

m = StandardCrossAttnUZ(L=L, n_samples=NS, L_u=L_u, n_ctx=4)
with torch.no_grad():
    e_s = m._context(s_fixed)
    q = m.q_proj(m.u_ln(u).unsqueeze(-1))
    k = m.k_proj(e_s)
    w = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * m.scale, dim=-1)
check("attention weights sum to 1 over the context axis",
      bool(torch.allclose(w.sum(-1), torch.ones_like(w.sum(-1)), atol=1e-5)))
check("attention weights are not all-equal across queries",
      float(w.std(1).mean()) > 1e-6, f"std across queries = {float(w.std(1).mean()):.3e}")

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
