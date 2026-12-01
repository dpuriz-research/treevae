"""Independent conditional and prediction checks for the LTN Gibbs sampler."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scipy.integrate import quad
from scipy.special import expit
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from treevae import ltn_gibbs as G


class LTNGibbsTests(unittest.TestCase):
    def test_optimized_precision_sweep_matches_direct_inverse(self):
        """Reference uses fresh principal-block inverses, not rank updates."""
        for p in [2, 6]:
            for seed in range(4):
                source = np.random.default_rng(seed)
                x = source.normal(size=(20, p)); S = x.T@x
                x = source.normal(size=(p, p)); omega = x.T@x+np.eye(p)
                tau = np.full((p, p), .3); lam = 3.
                reference = omega.copy(); rng = np.random.default_rng(seed+10)
                for k in range(p):
                    idx = np.r_[0:k,k+1:p]
                    inv11 = np.linalg.inv(reference[np.ix_(idx,idx)])
                    gamma = rng.gamma(11.,2./(S[k,k]+lam))
                    precision = (S[k,k]+lam)*inv11+np.diag(1/tau[idx,k])
                    beta = -np.linalg.solve(precision,S[idx,k])+np.linalg.solve(
                        np.linalg.cholesky(precision).T,rng.normal(size=p-1))
                    reference[idx,k] = beta; reference[k,idx] = beta
                    reference[k,k] = gamma+beta@inv11@beta
                actual,sigma = G.draw_omega(S,20,omega,tau,lam,np.random.default_rng(seed+10),True)
                np.testing.assert_allclose(actual,reference,rtol=1e-10,atol=1e-10)
                np.testing.assert_allclose(sigma@actual,np.eye(p),atol=1e-10)

    def test_one_node_precision_returns_covariance(self):
        omega,sigma = G.draw_omega(np.array([[4.]]),10,np.ones((1,1)),np.zeros((1,1)),2.,np.random.default_rng(5),True)
        np.testing.assert_allclose(omega*sigma,1.)

    def test_augmented_gaussian_conditional_moments(self):
        import torch
        torch.set_num_threads(4)
        n = 40000; rng = np.random.default_rng(60)
        omega = np.array([[2.,.5,-.2],[.5,1.5,.3],[-.2,.3,1.2]])
        mu = np.array([.2,-1.,2.]); kappa = np.tile([2.,-1.,.5],(n,1))
        w = np.tile([.5,0.,3.],(n,1))
        covariance = np.linalg.inv(omega+np.diag(w[0]))
        mean = covariance@(omega@mu+kappa[0])
        draws = G.draw_psi(kappa,w,omega,mu,rng)
        z = (draws.mean(0)-mean)/np.sqrt(np.diag(covariance)/n)
        self.assertLess(np.abs(z).max(),5.)
        self.assertLess(np.linalg.norm(np.cov(draws,rowvar=False)-covariance)/np.linalg.norm(covariance),.035)

    def test_hyperprior_scales_use_new_lambda(self):
        sampler = G.LTNGibbs(lam=None,seed=3).init(np.full((2,2),10.),np.full((2,2),4.))
        with patch.object(G,'draw_lambda',return_value=123.) as draw_lambda, patch.object(G,'draw_tau',return_value=np.ones((2,2))) as draw_tau:
            sampler.step()
        draw_lambda.assert_called_once()
        self.assertEqual(draw_tau.call_args.args[1],123.)
        fixed = G.LTNGibbs(lam=10.,seed=3).init(np.full((2,2),10.),np.full((2,2),4.))
        with patch.object(G,'draw_lambda') as draw_lambda:
            fixed.step()
        draw_lambda.assert_not_called()

    def test_predictive_zeros_match_binomial_logistic_normal_integral(self):
        draws = dict(mu=np.zeros((1,1)),Omega=np.ones((1,1,1)))
        left = np.array([[1.,0.]]); parent = np.ones((1,2)); n = 40000
        counts = G.generate(draws,n,10,left,parent,np.random.default_rng(10))
        expected = quad(lambda z:(1-expit(z))**10*norm.pdf(z),-12,12)[0]
        observed = (counts[:,0]==0).mean()
        self.assertLess(abs(observed-expected),5*np.sqrt(expected*(1-expected)/n))
        np.testing.assert_array_equal(counts.sum(1),10)


if __name__ == '__main__': unittest.main()
