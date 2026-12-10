"""Four independently initialized DE ensembles for folded matched likelihoods with diffuse ridges."""
import sys
import time
import json
import emcee
import numpy as np
from stageb_sampler import OUT,PILOT
from stageb_windows import EventTarget
from koi97_ablate import diagnostics

def chain(k,idx):
    base=OUT/'chains'/f'ens_{k}_{idx}.npz'
    if base.exists():return
    m=EventTarget(k,'fold');seed=k+by(idx);rng=np.random.default_rng(seed);tic=time.perf_counter()
    with np.load(OUT/'chains'/f'A_{k}_fold.npz') as d:
        old=d['x']
    with np.load(PILOT/'refined'/f'{k}_source.npz') as d:
        pilot=d['x'][idx,::31];pilot=np.column_stack([pilot,rng.uniform(-7.999,-2.001,len(pilot))])
    cloud=np.vstack([old[idx,::13],pilot]);logp=np.array([m.logp(v) for v in cloud])
    cloud=cloud[np.isfinite(logp)&(logp>np.nanmax(logp)-80)]
    _,indices=np.unique(cloud,axis=0,return_index=True);cloud=cloud[indices]
    n=30
    pos=cloud[rng.choice(len(cloud),n,replace=False)]
    sampler=emcee.EnsembleSampler(n,m.dim,m.logp,moves=[(emcee.moves.DEMove(),.72),(emcee.moves.DESnookerMove(),.10),(emcee.moves.StretchMove(a=1.7),.18)])
    sampler.random_state=np.random.RandomState(seed).get_state();sampler.run_mcmc(pos,2300,skip_initial_state_check=True)
    np.savez_compressed(base,walkers=sampler.get_chain(discard=600,thin=2),accept=sampler.acceptance_fraction,
        seed=seed,seconds=time.perf_counter()-tic)

def by(i):return 901990+711*i

def finish(k):
    m=EventTarget(k,'fold');raw=[];means=[];seconds=0;accept=[]
    for i in range(4):
        with np.load(OUT/'chains'/f'ens_{k}_{i}.npz') as f:
            walkers=f['walkers'];seconds+=float(f['seconds']);accept.append(f['accept'].mean())
        rng=np.random.default_rng(k+722+i);n=len(walkers)
        # One random walker per sweep forms a marginal trace per independent ensemble.
        raw.append(walkers[np.arange(n),rng.integers(walkers.shape[1],size=n)])
        # Batch means of the whole ensemble reveal slow drift hidden by walker switching.
        physical=np.array([m.decode(v)[1] for v in walkers.reshape(-1,m.dim)]).reshape(n,-1,10)
        means.append(np.concatenate([walkers,physical],axis=2).mean(1))
    x=np.stack(raw);p=np.array([[m.decode(v)[1] for v in row] for row in x])
    vals=np.concatenate([x,p],axis=2);r,e=diagnostics(vals)
    mu=np.stack(means);batch=mu[:,:800].reshape(4,10,80,-1).mean(2)
    ess_batch=vals.var(axis=(0,1),ddof=1)/(batch.var(axis=(0,1),ddof=1)/40)
    rb,eb=diagnostics(mu)
    info=dict(rhat=float(max(r)),ess=float(min(e.min(),ess_batch.min())),ensemble_mean_rhat=float(rb.max()),
        batch_ess=float(ess_batch.min()),seconds=seconds,accept=accept,chain_rho=np.median(p[:,:,0],axis=1).tolist())
    info['passed']=bool(info['rhat']<=1.01 and info['ess']>=400 and rb.max()<=1.05)
    path=OUT/'chains'/f'A_{k}_ensemble'
    np.savez_compressed(path.with_suffix('.npz'),x=x,physical=p)
    path.with_suffix('.json').write_text(json.dumps(info,indent=2))
    print(info)
if __name__=='__main__':
    k=int(sys.argv[1]);i=sys.argv[2]
    if i=='finish':finish(k)
    else:chain(k,int(i))
