#!/usr/bin/env python
"""The tail temperature reaches GENERATION for every family, and reaches the
LIKELIHOOD for none of them.

That split is the whole contract: it is why a temperature sweep needs no
retraining, and why every checkpoint trained before this knob existed can be
rescored at any temperature.
"""
import sys

sys.path.insert(0, "src")

import torch

from treevae.dm import FlatDMVAE, TreeDMVAE
from treevae.ltn_cov import LNCovVAE, LTNCovVAE
from treevae.model import FlatVAE, TreeRatioVAE
from treevae.pln import PLNTreeVAE, PLNVAE

torch.manual_seed(0)
K, NB, B, DEPTH = 12, 3, 24, 2000


def toy_tree(k):
    left, parent = torch.zeros(k - 1, k), torch.zeros(k - 1, k)
    for i in range(k - 1):
        left[i, i] = 1.0
        parent[i, i:] = 1.0
    return left, parent


LEFT, PARENT = toy_tree(K)
TREE = dict(n_nodes=K - 1, left_mask=LEFT, parent_mask=PARENT)
BASE = dict(K=K, n_batches=NB, latent_dim=4, hidden=16, n_layers=1,
            count_depth=DEPTH, zero_inflated=False,
            batch_taxon_present=(torch.rand(NB, K) > 0.2).float(),
            batch_taxon_prev=torch.rand(NB, K).clamp(0.05, 0.95))

props = torch.distributions.Dirichlet(torch.ones(K)).sample((B,))
counts = torch.distributions.Multinomial(DEPTH, probs=props).sample()
s = torch.randint(0, NB, (B,))

FAMILIES = {
    "ltn":     lambda: TreeRatioVAE(**TREE, **BASE),
    "ln":      lambda: FlatVAE(**BASE),
    "dtm":     lambda: TreeDMVAE(**TREE, **BASE),
    "dm":      lambda: FlatDMVAE(**BASE),
    "ltn_cov": lambda: LTNCovVAE(**TREE, **BASE),
    "ln_cov":  lambda: LNCovVAE(**BASE),
    "pln":     lambda: PLNVAE(**BASE),
    "plntree": lambda: PLNTreeVAE(**TREE, **BASE),
}

T, C = 0.3, 0.05   # 0.05 bites at K=12; see comment in [3]
fail = 0


def check(name, ok, detail=""):
    global fail
    print(f"[{'ok ' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        fail += 1


for fam, make in FAMILIES.items():
    torch.manual_seed(7)
    m_off = make()
    state = m_off.state_dict()

    torch.manual_seed(7)
    m_on = make().set_tail_temperature(T, C)
    # [1] the knob adds NO parameters -- same state dict, so a checkpoint
    #     trained at T=1 loads into a T=0.3 model and vice versa.
    check(f"[1] {fam}: state dict unchanged",
          set(state) == set(m_on.state_dict()),
          f"({len(state)} tensors)")
    m_on.load_state_dict(state)

    m_off.eval(); m_on.eval()

    # [2] the LIKELIHOOD is untouched -- identical loss on identical input.
    torch.manual_seed(11)
    off = m_off.elbo(counts, s)
    torch.manual_seed(11)
    on = m_on.elbo(counts, s)
    l_off = off[0] if isinstance(off, tuple) else off
    l_on = on[0] if isinstance(on, tuple) else on
    l_off = l_off if torch.is_tensor(l_off) else torch.tensor(float(l_off))
    l_on = l_on if torch.is_tensor(l_on) else torch.tensor(float(l_on))
    check(f"[2] {fam}: elbo bit-identical", bool(torch.equal(l_off, l_on)),
          f"{float(l_off):.6f} vs {float(l_on):.6f}")

    # [3] GENERATION changes. Asserted on the COMPOSITION, not on richness:
    #     at K=12 with an untrained decoder the richness effect can round to
    #     nothing, and a check that passes because the transform did nothing is
    #     worse than no check. Richness direction is asserted separately.
    with torch.no_grad():
        torch.manual_seed(23)
        p_off, c_off = m_off.generate(0, 64, mode="prior", return_counts=True)
        torch.manual_seed(23)
        p_on, c_on = m_on.generate(0, 64, mode="prior", return_counts=True)
    moved = float((p_on - p_off).abs().max())
    check(f"[3] {fam}: composition responds to T", moved > 1e-6,
          f"max|dp|={moved:.3e}")
    # [3b] Richness must not RISE. Asserted on EXPECTED richness at a fixed
    #      reference depth, E[R | p, N] = sum_k {1 - (1 - p_k)^N}, not on a
    #      drawn count: the draw is unpaired across the two runs (a different p
    #      consumes the RNG differently), which on PLN's near-zero untrained
    #      rates is pure noise. E[R] is deterministic in p, and since the tail
    #      transform moves mass from small p to large p while each term is
    #      concave in p_k, it cannot increase -- so this is exact, not a
    #      tolerance.
    def exp_richness(pr, n=DEPTH):
        return float((1.0 - (1.0 - pr.double()).clamp_min(0.0) ** n).sum(-1).mean())
    r_off, r_on = exp_richness(p_off), exp_richness(p_on)
    check(f"[3b] {fam}: expected richness does not rise", r_on <= r_off + 1e-9,
          f"E[R] {r_off:.2f} -> {r_on:.2f}")

    # [4] T=1.0 generation is bit-identical to no temperature at all.
    torch.manual_seed(7)
    m_one = make().set_tail_temperature(1.0, C)
    m_one.load_state_dict(state); m_one.eval()
    with torch.no_grad():
        torch.manual_seed(23)
        _, c_one = m_one.generate(0, 64, mode="prior", return_counts=True)
    check(f"[4] {fam}: T=1 is the identity", bool(torch.equal(c_off, c_one)))

print("\nFAILED" if fail else "\nALL PASS")
sys.exit(1 if fail else 0)
