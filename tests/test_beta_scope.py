"""Beta changes u regularization without changing auxiliary KL gradients."""
from types import SimpleNamespace
import unittest
import torch
from treevae.model import assemble_loss

class BetaScopeTest(unittest.TestCase):
    def test_u_only_gradient_weights(self):
        for beta in (.05, 1., 100.):
            for mode in ("elbo", "elbo_mrvi"):
                with self.subTest(beta=beta, mode=mode):
                    recon, u, subj, z, output = [torch.tensor(float(i), requires_grad=True) for i in range(1, 6)]
                    model = SimpleNamespace(beta_scope="u", loss_mode=mode, kl_z_weight=.3)
                    assemble_loss(model, recon, u, subj, z, beta, extra=output).backward()
                    self.assertAlmostEqual(recon.grad.item(), 1.)
                    self.assertAlmostEqual(u.grad.item(), beta, places=5)
                    self.assertAlmostEqual(subj.grad.item(), 1.)
                    self.assertAlmostEqual(output.grad.item(), 1.)
                    if mode == "elbo": self.assertIsNone(z.grad)
                    else: self.assertAlmostEqual(z.grad.item(), .3)

    def test_historical_and_unit_beta_compatibility(self):
        old = SimpleNamespace(loss_mode="elbo_mrvi", kl_z_weight=.3)
        new = SimpleNamespace(beta_scope="u", loss_mode="elbo_mrvi", kl_z_weight=.3)
        self.assertAlmostEqual(assemble_loss(old, 1., 2., 3., 4., 10., extra=5.), 113.)
        self.assertEqual(assemble_loss(old, 1., 2., 3., 4., 1., extra=5.), assemble_loss(new, 1., 2., 3., 4., 1., extra=5.))

if __name__ == "__main__": unittest.main()
