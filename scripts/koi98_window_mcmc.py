"""Independent exact Metropolis runs for unbinned event and quarter-block fits."""
import json
import sys
from time import perf_counter

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp
from koi97_ablate import Proposal, diagnostics
from koi97_event_noise import EventNoise, Events
from koi97_models import physical
from stellar_mcmc import Transport
from koi98_window import ROOT, OUT, BLOCKS, LEVELS, Window

NAMES=['rho','b','r','q1','q2','h','k','epoch_seconds','host_fraction','depth_sd']

class Target:
    def __init__(self,tag):
        self.tag=tag;self.legacy=tag=='97_check'
        self.zero='zero' in tag
        self.model=Window(97 if self.legacy else 98,'nodil' not in tag and not self.legacy,
                          legacy_grid=self.legacy)
        data=self.model.data
        self.mask=np.ones(self.model.n,bool)
        for j,group in enumerate(BLOCKS,1):
            if f'omit{j}' in tag:self.mask=~np.isin(data['quarter'],group)
        if tag=='98_same82':
            with np.load(ROOT/'results/stellar_validation/observation_98.npz') as f:
                self.mask=np.isin(data['epoch'],f['epochs'][f['split']==1])
            assert self.mask.sum()==82
        if self.legacy:
            ref=EventNoise(Events());self.bounds=ref.lo,ref.hi
            self.model.transit.density_bounds=ref.transit.density_bounds
            raw=np.load(ROOT/'results/koi97_model_diagnostics/event_noise_chain.npz')['chain']
            self.pool=raw.reshape(-1,10)[:,:9]
        else:
            mode=self.model.fit.mode
            name=f'98_{mode}_1800.npz'
            raw=np.load(ROOT/'results/stellar_validation'/name)['x']
            self.pool=raw.reshape(-1,raw.shape[-1])
            if not self.zero:
                native=np.median(self.pool,0)
                v,p,_=self.model.fit.unpack(native)
                mt=self.model.terms(self.model.grid(v,p[8]))
                obj=lambda s:-self.model.likelihood(mt,np.exp(s))[self.mask].sum()
                opt=minimize_scalar(obj,bounds=(-7.99,-2.01),method='bounded').x
                rng=np.random.default_rng(73)
                self.pool=np.column_stack([self.pool,rng.normal(opt,.15,len(self.pool))])
    def decode(self,x):
        if self.legacy:
            if np.any(x<=self.bounds[0]) or np.any(x>=self.bounds[1]):raise ValueError('archived support')
            v=x[:8];rho,h,k,_=physical(self.model.fit.row,self.model.fit.names,v)
            return v,np.array([10**rho,*v[1:5],h,k,v[7],1.,np.exp(x[-1])]),-.5*(x[5:7]@x[5:7])
        if not self.zero and not -8<x[-1]<-2:raise ValueError('depth prior')
        v,p,lp=self.model.fit.unpack(x if self.zero else x[:-1])
        return v,np.r_[p,0. if self.zero else np.exp(x[-1])],lp
    def lp(self,x):
        try:
            v,p,prior=self.decode(x)
            terms=self.model.terms(self.model.grid(v,p[8]))
            event=self.model.likelihood(terms,p[9])
            return prior+event[self.mask].sum()
        except (ValueError,OverflowError,FloatingPointError):return -np.inf

class FixedProposal:
    def __init__(self,parts,weights):
        self.parts=parts;self.weights=np.asarray(weights)/sum(weights)
    def sample(self,n,rng):
        ids=rng.choice(len(self.parts),n,p=self.weights)
        out=np.empty((n,len(self.parts[0].center)))
        for j,dist in enumerate(self.parts):
            if any(ids==j):out[ids==j]=dist.rvs(sum(ids==j),rng)
        return out
    def logpdf(self,z):
        return logsumexp([np.log(w)+p.logpdf(z) for w,p in zip(self.weights,self.parts)],axis=0)

def run(tag,n,adaptation_sources=()):
    seed=205123+sum(map(ord,tag))+n
    rng=np.random.default_rng(seed); start=perf_counter()
    target=Target(tag)
    if adaptation_sources:
        pilots=[]
        for item in adaptation_sources:
            a=np.load(OUT/item)['x']
            if target.zero and a.shape[-1]==target.pool.shape[1]+1:a=a[:,:,:-1]
            if a.shape[-1]!=target.pool.shape[1]:raise ValueError('incompatible pilot coordinates')
            pilots.append(a[:,::max(1,a.shape[1]//1200)].reshape(-1,a.shape[-1]))
        target.pool=np.concatenate(pilots)
    chart=Transport(target.pool);z,_=chart.transform(target.pool)
    loc=np.median(z,axis=0);cov=np.cov(z.T)
    L=np.linalg.cholesky(cov)
    # Fixed affine and triangular maps serve only as proposal coordinates.
    def native(a):
        return chart.transform(loc+np.atleast_2d(a)@L.T,inverse=True)
    def scores(a):
        x=native(a);jac=chart.transform(x)[1]
        return np.array([target.lp(s) for s in x])-jac
    zero=np.zeros(len(loc))
    const=scores(zero)[0]
    def objective(a):
        lp=scores(a)[0]
        return const-lp if np.isfinite(lp) else 1e20
    best=minimize(objective,zero,method='BFGS',jac='2-point',options={'gtol':.01,'maxiter':90,'finite_diff_rel_step':.0001})
    center=best.x
    # Finite differences around the fitted mode; use a broad proposal as insurance.
    d=len(center);steps=.04*np.eye(d); f0=objective(center)
    H=np.zeros((d,d))
    for j in range(d):
        H[j,j]=(objective(center+steps[j])+objective(center-steps[j])-2*f0)/.04**2
        for k in range(j):
            H[k,j]=H[j,k]=(objective(center+steps[j]+steps[k])-objective(center+steps[j]-steps[k])
                    -objective(center-steps[j]+steps[k])+objective(center-steps[j]-steps[k]))/(4*.04**2)
    eig,V=np.linalg.eigh(H);C=(V/np.clip(eig,.035,1e4))@V.T
    broad=Proposal(center,C*1.7,5)
    prop=FixedProposal([broad,Proposal(zero,np.eye(d),6)],[.85,.15])
    pilot_stats=[]
    for size in (1600,2500):
        z=prop.sample(size,rng); logw=scores(z)-prop.logpdf(z)
        w=np.exp(logw-logsumexp(logw));mean=w@z;dev=z-mean
        cov=(dev.T*w)@dev+.025*C
        prop=FixedProposal([Proposal(mean,cov*.93,9),broad,Proposal(zero,np.eye(d),6)],[.84,.13,.03])
        pilot_stats.append(float(1/(w@w)))
    z=prop.sample(4*n,rng); ratio=(scores(z)-prop.logpdf(z)).reshape(4,n)
    samples=native(z).reshape(4,n,d)
    retained=[];acc=[]
    for g,rat in zip(samples,ratio):
        first=np.flatnonzero(np.isfinite(rat))[0]
        assert first<n//5
        state=first;indices=[]
        for j in range(first+1,n):
            if np.log(rng.random())<rat[j]-rat[state]:state=j
            if j>=n//5:indices.append(state)
        acc.append(len(set(indices))/len(indices));retained.append(g[indices])
    x=np.array(retained)
    p=np.array([target.decode(s)[1] for s in x.reshape(-1,d)]).reshape(4,-1,10)
    active=np.ptp(p,axis=(0,1))>0
    r,e=diagnostics(np.concatenate([x,p[:,:,active]],axis=2))
    info=dict(tag=tag,seed=seed,steps=n,proposal_pilot_files=list(adaptation_sources),retained=x.shape[1],max_rhat=float(max(r)),min_ess=float(min(e)),
        rho_ess=float(e[d]),chain_medians=np.median(p[:,:,0],axis=1).tolist(),passed=bool(max(r)<=1.01 and min(e)>=400),
        acceptance=acc,pilot_ess=pilot_stats,seconds=perf_counter()-start,epochs=int(target.mask.sum()),
        points=int(np.sum(target.mask[target.model.event])),columns=NAMES,quantiles=np.quantile(p,LEVELS,axis=(0,1)).T.tolist())
    np.savez_compressed(OUT/f'{tag}_{n}.npz',x=x,physical=p)
    (OUT/f'{tag}_{n}.json').write_text(json.dumps(info,indent=2))
    print(tag,n,info['max_rhat'],info['min_ess'],info['quantiles'][0],flush=True)
    return info

def select_run(tag,eligible):
    for n in eligible:
        source=OUT/f'{tag}_{n}.json'
        if source.exists():
            info=json.loads(source.read_text())
            if info['passed']:
                (OUT/f'run_{tag}.json').write_text(json.dumps(info,indent=2))
                return info
    return None

def fit(tag):
    selected=OUT/f'run_{tag}.json'
    if selected.exists() and json.loads(selected.read_text())['passed']:return
    for n in (2400,7500,20000):
        f=OUT/f'{tag}_{n}.json'
        info=json.loads(f.read_text()) if f.exists() else run(tag,n)
        if info['passed']:break
    (OUT/f'run_{tag}.json').write_text(json.dumps(info,indent=2))
if __name__=='__main__':
    for tag in sys.argv[1:]:fit(tag)
