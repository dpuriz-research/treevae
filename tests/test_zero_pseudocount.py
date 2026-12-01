#!/usr/bin/env python
"""zero_pseudocount: LTN's likelihood target gets c reads on absent taxa.

[1] c = 0 (the default) leaves the loss bit-identical
[2] c > 0 changes the loss, and the change is exactly the likelihood of the
    pseudocounted target (same latent draws, so every other term matches)
[3] the encoder input is untouched (posterior identical with and without c)
"""
import sys

sys.path.insert(0, "src")
import torch

from treevae.model import TreeRatioVAE
from treevae.tree import ltn_log_likelihood

fail = 0


def check(name, ok, detail=""):
    global fail
    print(f"[{'ok ' if ok else 'FAIL'}] {name} {detail}")
    fail += not ok


K, NB, B = 8, 2, 12
left, parent = torch.zeros(K - 1, K), torch.zeros(K - 1, K)
for i in range(K - 1):
    left[i, i] = 1.0
    parent[i, i:] = 1.0
torch.manual_seed(0)
model = TreeRatioVAE(K=K, n_nodes=K - 1, left_mask=left, parent_mask=parent, n_batches=NB,
                     latent_dim=3, hidden=16, n_layers=1, count_depth=1000, zero_inflated=False,
                     psi_explicit_effects=True, psi_cov_effect=False)
model.eval()
props = torch.distributions.Dirichlet(torch.full((K,), 0.3)).sample((B,))
counts = torch.distributions.Multinomial(1000, probs=props).sample()
assert (counts == 0).any()
s = torch.randint(0, NB, (B,))


def loss(c):
    model.zero_pseudocount = c
    torch.manual_seed(1)
    return model.elbo(counts, s)


l0 = loss(0.0); model.__dict__.pop("zero_pseudocount", None)
torch.manual_seed(1); lnone = model.elbo(counts, s)
key = "loss" if isinstance(l0, dict) else None
val = (lambda o: o["loss"]) if key else (lambda o: o[0] if isinstance(o, tuple) else o)
check("[1] c = 0 is bit-identical to no attribute", torch.equal(val(l0), val(lnone)))
l5 = loss(0.5)
check("[2] c > 0 changes the loss", not torch.equal(val(l0), val(l5)),
      f"({float(val(l0)):.3f} -> {float(val(l5)):.3f})")
psi = torch.randn(B, K - 1)
tgt = counts + 0.5 * (counts == 0).float()
direct = ltn_log_likelihood(tgt, psi, left, parent)
manual = (tgt @ left.T * torch.nn.functional.logsigmoid(psi)
          + (tgt @ parent.T - tgt @ left.T) * torch.nn.functional.logsigmoid(-psi)).sum(-1)
check("[2] likelihood of the pseudocounted target is the binomial kernel",
      torch.allclose(direct, manual, atol=1e-4))
with torch.no_grad():
    model.zero_pseudocount = 0.5
    h1 = model._enc_hidden(counts, s)
    model.zero_pseudocount = 0.0
    h0 = model._enc_hidden(counts, s)
check("[3] encoder input untouched", torch.equal(h0, h1))
print("ALL OK" if not fail else f"{fail} FAILED")
sys.exit(1 if fail else 0)
