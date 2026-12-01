#!/usr/bin/env python
"""Compare the port directly with the pinned, unchanged R source sampler."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'src'))
from treevae import ltn_gibbs as G
OUT=ROOT/'outputs/ltn_source_reproduction_20261110/source_check'


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    # Six-leaf ladder, with 50 observations: interior nodes retain information
    # and mix well, allowing a direct posterior comparison rather than a test
    # dominated by the deliberately separate high-depth/all-zero stress case.
    p=5; left=np.zeros((p,p+1));parent=np.zeros_like(left)
    for k in range(p):left[k,k]=1.;parent[k,k:]=1.
    rng=np.random.default_rng(22051)
    precision=np.diag(np.full(p,1.5))+np.diag(np.full(p-1,.3),1)+np.diag(np.full(p-1,.3),-1)
    psi=rng.multivariate_normal(np.linspace(-1,1,p),np.linalg.inv(precision),size=50)
    proportions=G.psi_to_props(psi,left,parent)
    counts=np.stack([rng.multinomial(200,q) for q in proportions])
    Y,YL=G.node_counts(counts,left,parent)
    np.savez(OUT/'fixture.npz',Y=Y,YL=YL,counts=counts,left=left,parent=parent)
    for name,array in [('Y',Y),('YL',YL),('Omega0',precision)]:np.savetxt(OUT/(name+'.csv'),array,delimiter=',')
    X=np.column_stack([np.ones(50),np.linspace(-1,1,50),rng.normal(size=50)])
    np.savetxt(OUT/'mixed_X.csv',X,delimiter=',')
    np.savetxt(OUT/'mixed_psi.csv',psi,delimiter=',')
    np.savetxt(OUT/'mixed_phi.csv',np.linspace(.5,2,5),delimiter=',')
    np.savetxt(OUT/'mixed_groups.csv',np.arange(50)%5,delimiter=',')


def deterministic():
    class Variates:
        def standard_normal(self,size):return np.zeros(size)
        def gamma(self,shape,scale):return 1.
    fixture=np.load(OUT/'fixture.npz');Y,YL=fixture['Y'],fixture['YL']
    omega=np.loadtxt(OUT/'Omega0.csv',delimiter=',');mu=np.zeros(5);rng=Variates()
    psi=G.draw_psi(YL-Y/2,np.full_like(Y,.2),omega,mu,rng)
    mu=G.draw_mu(psi,omega,rng);delta=psi-mu
    omega=G.draw_omega(delta.T@delta,len(Y),omega,np.full((5,5),1/.7),10.,rng)
    reference=json.loads((OUT/'r_deterministic.json').read_text())
    reference_psi=np.array([r['mean'] for r in reference['conditionals'][:len(Y)]])
    errors=dict(psi=float(np.abs(psi-reference_psi).max()),mu=float(np.abs(mu-reference['mu']).max()),
                precision=float(np.abs(omega-reference['Omega']).max()))
    assert max(errors.values())<1e-9,errors
    (OUT/'deterministic_agreement.json').write_text(json.dumps(errors,indent=2)+'\n')
    print('Original R versus Python conditional algebra:',errors,flush=True)


def chain(index,iters):
    fixture=np.load(OUT/'fixture.npz');start=time.time()
    draws=G.LTNGibbs(lam=10.,seed=[101,202][index]).run(fixture['Y'],fixture['YL'],iters,iters//2,3)
    np.savez_compressed(OUT/f'python_chain{index}.npz',**draws,seconds=time.time()-start)
    print('Python chain',index,'seconds',time.time()-start,flush=True)


def mixed():
    from ltn_paper_mixed import coefficient_conditional
    X=np.loadtxt(OUT/'mixed_X.csv',delimiter=',');psi=np.loadtxt(OUT/'mixed_psi.csv',delimiter=',')
    phi=np.loadtxt(OUT/'mixed_phi.csv',delimiter=',');groups=np.loadtxt(OUT/'mixed_groups.csv',delimiter=',').astype(int)
    omega=np.loadtxt(OUT/'Omega0.csv',delimiter=',')
    reference=json.loads((OUT/'r_mixed_conditionals.json').read_text())
    gamma=[]
    for group in range(5):
        selected=groups==group
        cov=np.linalg.inv(omega+selected.sum()*np.diag(phi))
        gamma.append(cov@(psi[selected].sum(0)*phi))
    gamma=np.asarray(gamma)
    mean,cov,denominator=coefficient_conditional(X,psi-gamma[groups],phi)
    errors=dict(subject_mean=float(np.abs(gamma-reference['gamma']).max()),
                coefficient_mean=float(np.abs(mean-reference['B']).max()),
                coefficient_row_covariance=float(np.abs(cov-reference['row_covariance']).max()))
    assert max(errors.values())<1e-10,errors
    (OUT/'mixed_conditional_agreement.json').write_text(json.dumps(errors,indent=2)+'\n')
    print('Mixed Gaussian blocks versus expressions extracted from original R:',errors,flush=True)


def compare():
    results={}
    for implementation in ['r','python']:
        chains=[]
        for k in range(2):
            path=OUT/f'{implementation}_chain{k}'
            source=json.loads(path.with_suffix('.json').read_text()) if implementation=='r' else np.load(path.with_suffix('.npz'))
            mu=np.asarray(source['mu']); omega=np.asarray(source['Omega']);sigma=np.linalg.inv(omega)
            chains.append(np.concatenate([mu,np.diagonal(sigma,axis1=1,axis2=2),omega[:,np.triu_indices(5)[0],np.triu_indices(5)[1]]],axis=1))
        x=np.stack(chains);c,n,p=x.shape
        W=x.var(1,ddof=1).mean(0);B=n*x.mean(1).var(0,ddof=1)
        rhat=np.sqrt(((n-1)/n*W+B/n)/W)
        batches=x[:,:n//50*50].reshape(c,50,-1,p).mean(2).reshape(-1,p)
        results[implementation]=dict(mean=x.mean((0,1)),mcse=batches.std(0,ddof=1)/np.sqrt(c*50),
                                      rhat_max=float(rhat.max()))
    z=(results['python']['mean']-results['r']['mean'])/np.sqrt(results['python']['mcse']**2+results['r']['mcse']**2)
    report=dict(monitored_parameters=len(z),max_abs_mcse_z=float(np.abs(z).max()),
                r_rhat_max=results['r']['rhat_max'],python_rhat_max=results['python']['rhat_max'],
                mean_abs_difference=float(np.abs(results['python']['mean']-results['r']['mean']).mean()),
                z=z.tolist(),r_mean=results['r']['mean'].tolist(),python_mean=results['python']['mean'].tolist())
    (OUT/'posterior_agreement.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['prepare','deterministic','chain','compare','mixed']);a.add_argument('--chain',type=int,default=0);a.add_argument('--iters',type=int,default=12000);args=a.parse_args()
    if args.mode=='chain':chain(args.chain,args.iters)
    else:globals()[args.mode]()
