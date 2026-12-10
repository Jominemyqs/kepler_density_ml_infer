"""Joint physical + GP inference. Frozen proposals; exact independent MH acceptance."""
import argparse
import json
from time import perf_counter
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import norm
from stellar_mcmc import Transport
from koi97_bench_refine import mixture
from koi97_ablate import diagnostics,Proposal
from koi98_window_mcmc import FixedProposal,NAMES
from koi98_window_validate import samples
from koi98_gp import GP,OUT,Target,BOUNDS,jsonout

def imaging_logratio(p):
    # Switch the density in f, retaining the native contrast coordinate and its Jacobian.
    f=p[8];rc=f**-.5
    delta=2.5*np.log10(f/(1-f))
    return (norm.logpdf(rc,1.3174,.0493)-norm.logpdf(delta,.44,.10)
            +np.log(.5*rc*(1-f)*np.log(10)/2.5))

def noise_proposal(gp,grid,sd,kernel):
    def objective(h):
        if np.any(h<BOUNDS[:,0]) or np.any(h>BOUNDS[:,1]):return 1e25
        return -gp.logs(grid,sd,*np.exp(h),kernel)[gp.events].sum()
    center=minimize(objective,np.log([50.,7.]),method='Nelder-Mead',
                    options={'xatol':1e-4,'fatol':1e-5}).x
    d=.012;E=np.eye(2)*d;v=objective(center)
    H=np.diag([(objective(center+s)+objective(center-s)-2*v)/d**2 for s in E])
    H[0,1]=H[1,0]=(objective(center+E[0]+E[1])-objective(center+E[0]-E[1])
                      -objective(center-E[0]+E[1])+objective(center-E[0]-E[1]))/(4*d*d)
    eig,V=np.linalg.eigh(H)
    return center,(V/np.maximum(eig,1))@V.T

def run(tag,kernel,n,imaging=False):
    label=f'{tag}_N{kernel}'+('_image' if imaging else '')
    path=OUT/f'{label}_{n}.npz'
    if path.exists() and path.with_suffix('.json').exists():return
    tic=perf_counter();seed=57421+sum(ord(c)*(i+1) for i,c in enumerate(label))+n
    rng=np.random.default_rng(seed)
    target=Target(tag);m=target.model
    gp=GP(tag,target.mask[m.event],target)
    _,archive,_=samples(tag)
    pool=archive[:,::max(1,archive.shape[1]//600)].reshape(-1,archive.shape[-1])
    chart=Transport(pool);z,_=chart.transform(pool)
    v,p,_=target.decode(pool[len(pool)//2]);grid=m.grid(v,p[8])
    center,cov=noise_proposal(gp,grid,p[9],kernel)
    def batch_scores(z):
        ans=np.full(len(z),-np.inf);x=chart.transform(z[:,:-2],inverse=True)
        jac=chart.transform(x)[1]
        for j,(u,h) in enumerate(zip(x,z[:,-2:])):
            if np.any(h<BOUNDS[:,0]) or np.any(h>BOUNDS[:,1]):continue
            try:
                v,p,lp=target.decode(u)
                logs=gp.logs(m.grid(v,p[8]),p[9],*np.exp(h),kernel)
                ans[j]=logs[gp.events].sum()+lp-jac[j]+(imaging_logratio(p) if imaging else 0.)
            except (ValueError,OverflowError,FloatingPointError):continue
        return ans,x
    # Whiten hypercoordinates to the conditional curvature, only for the proposal.
    L=np.linalg.cholesky(cov)
    training=np.column_stack([z,rng.normal(size=(len(z),2))])
    pilot_ess=[]
    for it,size in enumerate((1000,1800,4*n)):
        proposal=FixedProposal(*mixture(training,seed+it))
        # Keep upper-tail physics and noise proposal support after adaptation.
        raw=np.concatenate([proposal.sample(min(600,size-i),rng) for i in range(0,size,600)])
        ratios=[];xs=[]
        for i in range(0,size,500):
            chunk=raw[i:i+500].copy()
            chunk[:,-2:]=center+chunk[:,-2:]@L.T
            lp,x=batch_scores(chunk)
            ratios.extend(lp-proposal.logpdf(raw[i:i+500]))
            xs.append(np.c_[x,chunk[:,-2:]])
        ratios=np.array(ratios)
        if it<2:
            w=np.exp(ratios-logsumexp(ratios))
            pilot_ess.append(float(1/(w@w)))
            training=np.concatenate([training[::4],raw[rng.choice(len(w),2200,p=w)]])
    ratios=ratios.reshape(4,n);states=np.concatenate(xs).reshape(4,n,-1)
    chains=[];acc=[]
    for rat,group in zip(ratios,states):
        state=np.flatnonzero(np.isfinite(rat))[0]
        ids=[]
        for j in range(state+1,n):
            if np.log(rng.random())<rat[j]-rat[state]:state=j
            if j>=n//5:ids.append(state)
        chains.append(group[ids]);acc.append(len(set(ids))/len(ids))
    chains=np.stack(chains);dim=chains.shape[-1]
    physical=np.array([np.r_[target.decode(u[:-2])[1],np.exp(u[-2:])] for u in chains.reshape(-1,dim)]).reshape(4,-1,12)
    active=np.ptp(physical,axis=(0,1))>0
    R,E=diagnostics(np.concatenate([chains,physical[:,:,active]],axis=2))
    info=dict(tag=tag,kernel=kernel,label=label,steps=n,seed=seed,pilot_ESS=pilot_ess,seconds=perf_counter()-tic,
        max_rhat=max(R),min_ess=float(np.min(np.nan_to_num(E,nan=0.0))),rho_ess=float(np.nan_to_num(E[dim],nan=0.)),passed=bool(max(R)<=1.01 and float(np.min(np.nan_to_num(E,nan=0.0)))>=400),
        accept=acc,names=NAMES+['amp_ppm','scale_min'],center=np.exp(center).tolist(),
        chain_rho_medians=np.median(physical[:,:,0],axis=1).tolist(),
        quantiles=np.quantile(physical,[.025,.16,.5,.84,.975],axis=(0,1)).T.tolist())
    np.savez_compressed(path,x=chains,physical=physical)
    jsonout(path.stem+'.json',info)
    print(label,n,round(info['max_rhat'],4),int(info['min_ess']),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('tag');ap.add_argument('kernel',type=int)
    ap.add_argument('--steps',type=int,default=1500);ap.add_argument('--imaging',action='store_true')
    a=ap.parse_args();run(a.tag,a.kernel,a.steps,a.imaging)

