"""Matrix-normal LTN mixed model for the v5 zero posterior-predictive check.

psi_i = X_i B + gamma_subject(i) + epsilon_i
B ~ MN(0, c*N*(X'X)^-1, I); gamma_g ~ N(0, Omega^-1)
epsilon_ij ~ N(0, phi_j^-1); phi_j ~ Gamma(1, rate=.001)
Omega ~ graphical_lasso(lambda=10).

This is the no-spike-and-slab model specified in v5 section 4.3. The public
repository supplies the related spike-and-slab sampler but not the Figure 10
driver. These Gaussian updates are its beta2, subject, and residual blocks;
the precision kernel is independently checked against the original R source.
It is a reconstruction of that experiment, not its unpublished driver.
"""
import sys
from pathlib import Path
import numpy as np
from scipy.special import logit

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'src'))
from treevae import ltn_gibbs as G


def coefficient_conditional(X, response, phi, c=100.):
    """Same mean and row covariance as the authors' beta2 matrix-normal block."""
    row_cov=np.linalg.inv(X.T@X)
    denominator=phi+1/(len(X)*c)
    mean=(row_cov@X.T@response)*(phi/denominator)[None,:]
    return mean,row_cov,denominator


class LTNMatrixNormalMixed:
    def __init__(self,Y,YL,X,groups,seed=1,lam=10.,gprior=100.):
        self.rng=np.random.default_rng(seed)
        self.Y=np.asarray(Y,float);self.kappa=np.asarray(YL,float)-self.Y/2
        self.X=np.asarray(X,float);self.groups=np.asarray(groups,int)
        self.N,self.p=self.Y.shape;self.g=int(self.groups.max())+1
        assert self.X.shape[0]==self.N and len(self.groups)==self.N
        assert np.linalg.matrix_rank(self.X)==self.X.shape[1]
        self.lam=lam;self.gprior=gprior
        ratio=np.divide(YL,self.Y,out=np.full_like(self.Y,.5),where=self.Y>0)
        ratio[ratio==0]=1e-5;ratio[ratio==1]=1-1e-5
        self.psi=logit(ratio)
        self.row_cov=np.linalg.inv(self.X.T@self.X)
        self.row_chol=np.linalg.cholesky(self.row_cov)
        self.B=self.row_cov@self.X.T@self.psi
        self.gamma=np.zeros((self.g,self.p));self.phi=np.ones(self.p)
        self.Omega=np.eye(self.p);self.tau=np.ones((self.p,self.p))
        self.group_n=np.bincount(self.groups,minlength=self.g)

    def step(self):
        rng=self.rng
        # Independent sample residuals make psi's conditional diagonal.
        mean=self.X@self.B+self.gamma[self.groups]
        w=G.draw_pg(self.Y,self.psi,rng)
        variance=1/(w+self.phi[None,:])
        self.psi=variance*(self.kappa+self.phi[None,:]*mean)+np.sqrt(variance)*rng.normal(size=self.psi.shape)
        # Gaussian subject effects, with a full regularized covariance.
        sums=np.zeros_like(self.gamma)
        np.add.at(sums,self.groups,self.psi-self.X@self.B)
        self.gamma=G.draw_psi(sums*self.phi,self.group_n[:,None]*self.phi,
                              self.Omega,np.zeros(self.p),rng)
        # Matrix-normal coefficients: no selection or spike-and-slab terms.
        denominator=self.phi+1/(self.N*self.gprior)
        mean=(self.row_cov@self.X.T@(self.psi-self.gamma[self.groups]))*(self.phi/denominator)
        self.B=mean+(self.row_chol@rng.normal(size=self.B.shape))/np.sqrt(denominator)
        residual=self.psi-self.X@self.B-self.gamma[self.groups]
        self.phi=np.maximum(rng.gamma(1+self.N/2,1/(.001+(residual**2).sum(0)/2)),1e-10)
        self.Omega=G.draw_omega(self.gamma.T@self.gamma,self.g,self.Omega,self.tau,self.lam,rng)
        self.tau=G.draw_tau(self.Omega,self.lam,rng)

    def run(self,iters=10000,burn=5000,thin=10,log_every=100):
        result={name:[] for name in ['B','gamma','phi','Omega']}
        for it in range(1,iters+1):
            self.step()
            if it>burn and (it-burn)%thin==0:
                for name in result:result[name].append(getattr(self,name).copy())
            if log_every and it%log_every==0:print('mixed iteration',it,'/',iters,flush=True)
        return {name:np.asarray(values) for name,values in result.items()}
