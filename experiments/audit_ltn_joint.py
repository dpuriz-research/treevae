#!/usr/bin/env python
"""IID exact-prior check of a complete fixed-lambda LTN Gibbs sweep.

Unlike a long-chain Geweke check, the prior side is rejection sampled and
replicates are independent. Bounded psi statistics avoid the graphical-lasso
prior's non-existent second moments for covariance and latent log odds.
"""
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'experiments')]
from treevae import ltn_gibbs as G
from audit_ltn_hyperprior import exact_prior


def main():
    import torch
    torch.set_num_threads(4)
    n = 20000; rng = np.random.default_rng(88701)
    omega, scales = exact_prior(rng, n)
    omega *= scales[:,None,None]/10.
    left = np.array([[1.,0.,0.],[0.,1.,0.]])
    parent = np.array([[1.,1.,1.],[0.,1.,1.]])
    def statistics(mu, om, psi):
        return np.r_[mu,mu**2,np.log(np.diag(om)),np.arctan(om[0,1]),np.arctan(psi[0])]
    before, after = [], []
    sampler = G.LTNGibbs(lam=10.,seed=88702)
    sampler.lam = 10.; sampler.N = 3; sampler.p = 2
    for j in range(n):
        sampler.Omega = omega[j]
        sampler.mu = rng.normal(0,np.sqrt(G.MU_PRIOR_VAR),2)
        sampler.psi = rng.multivariate_normal(sampler.mu,np.linalg.inv(sampler.Omega),size=3)
        sampler.tau = G.draw_tau(sampler.Omega,10.,rng)
        before.append(statistics(sampler.mu,sampler.Omega,sampler.psi))
        props = G.psi_to_props(sampler.psi,left,parent)
        counts = np.stack([rng.multinomial(30,q) for q in props])
        sampler.Y,sampler.YL = G.node_counts(counts,left,parent)
        sampler.kappa = sampler.YL-sampler.Y/2
        sampler.step()
        after.append(statistics(sampler.mu,sampler.Omega,sampler.psi))
    before,after = np.asarray(before),np.asarray(after)
    delta = after-before
    z = delta.mean(0)/(delta.std(0,ddof=1)/np.sqrt(n))
    names = ['mu0','mu1','mu0_squared','mu1_squared','log_omega00','log_omega11',
             'atan_omega01','atan_psi00','atan_psi01']
    results = dict(replicates=n,lambda_value=10.,N=3,depth=30,independent_exact_prior=True,
                   max_abs_z=float(np.abs(z).max()),statistics={
                       name:dict(before=float(before[:,k].mean()),after=float(after[:,k].mean()),z=float(z[k]))
                       for k,name in enumerate(names)})
    out = ROOT/'outputs/_audit/ltn_gibbs_verification_20261110/joint_invariance.json'
    out.write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results),flush=True)
    assert np.abs(z).max()<4.5


if __name__ == '__main__': main()
