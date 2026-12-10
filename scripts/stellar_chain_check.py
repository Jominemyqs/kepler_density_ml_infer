"""Refine poor-mixing fits with a fixed pilot proposal and symmetric local moves."""
import json
import sys
from time import perf_counter

import numpy as np
from scipy.special import logsumexp
from stellar_mcmc import Fit, Transport, mixture, diagnostics, OUT

def refine(i,mode,blocks=1400):
    path=OUT/f'run_{i}_{mode}.json'
    history=json.loads(path.read_text())
    if history[-1]['passed'] or any(a['draws']==('hybrid' if blocks==1400 else f'hybrid{blocks}') for a in history):return
    m=Fit(i,mode); start=perf_counter()
    seed=79605+blocks+i+sum(map(ord,mode));rng=np.random.default_rng(seed)
    groups=[]
    for trial in history[:3]:
        x=np.load(OUT/f"{i}_{mode}_{trial['draws']}.npz")['x']
        groups.append(x[:,::max(1,x.shape[1]//1600)].reshape(-1,m.dim))
    pool=np.concatenate(groups)
    tr=Transport(pool);z,_=tr.transform(pool)
    parts,weight=mixture(z,seed)
    def logq(v):
        zz,j=tr.transform(v)
        return logsumexp([np.log(a)+c.logpdf(zz) for a,c in zip(weight,parts)],axis=0)+j
    # Independent proposals for an iterated sampling/importance-resampling kernel.
    batch=8; size=blocks*4*batch
    ids=rng.choice(len(parts),size,p=weight); zz=np.zeros((size,m.dim))
    for ix,c in enumerate(parts):
        mask=ids==ix;zz[mask]=c.rvs(sum(mask),rng)
    v=np.concatenate([tr.transform(chunk,inverse=True) for chunk in np.array_split(zz,12)])
    lq=np.concatenate([logq(chunk) for chunk in np.array_split(v,12)]).reshape(blocks,4,batch)
    lp=np.asarray([m.logp(a) for a in v]).reshape(blocks,4,batch)
    v=v.reshape(blocks,4,batch,m.dim)
    current=pool[rng.integers(len(pool),size=4)].copy()
    logp=np.array([m.logp(a) for a in current])
    record=[];jump=local=0
    for j in range(blocks):
        ratios=np.c_[logp-logq(current),lp[j]-lq[j]]
        chosen=[rng.choice(batch+1,p=np.exp(row-logsumexp(row))) for row in ratios]
        for c,k in enumerate(chosen):
            if k:current[c]=v[j,c,k-1];logp[c]=lp[j,c,k-1];jump+=1
        for step in range(12):
            delta=pool[rng.integers(len(pool),size=4)]-pool[rng.integers(len(pool),size=4)]
            trial=current+delta*rng.choice([.12,.35,.72,1.],size=4)[:,None]
            ll=np.array([m.logp(a) for a in trial]);ok=np.log(rng.random(4))<(ll-logp)
            current[ok]=trial[ok];logp[ok]=ll[ok];local+=sum(ok)
        if j>=blocks//7:record.append(current.copy())
    x=np.stack(record,axis=1)
    p=np.array([m.unpack(a)[1] for a in x.reshape(-1,m.dim)]).reshape(4,-1,9)
    R,E=diagnostics(np.concatenate([x,p] if m.imaging or (m.mode=="blend_eclipse" and i!=5) else [x,p[:,:,:8]],axis=2))
    g=p[:,:,1]+p[:,:,2]>1
    gs=g.mean(1)
    if np.any(gs>.01) and np.any(gs<.99):
        rg,eg=diagnostics(g.astype(float)[:,:,None]);R=np.r_[R,rg];E=np.r_[E,eg]
    draws='hybrid' if blocks==1400 else f'hybrid{blocks}'
    info=dict(seed=seed,draws=draws,max_rhat=float(R.max()),min_ess=float(E.min()),rho_ess=float(E[m.dim]),
              passed=bool(R.max()<=1.01 and E.min()>=400),grazing_per_chain=gs.tolist(),elapsed=perf_counter()-start,
              global_move=jump/(4*blocks),local_move=local/(4*blocks*12))
    np.savez_compressed(OUT/f'{i}_{mode}_{draws}.npz',x=x,physical=p)
    (OUT/f'{i}_{mode}_{draws}.json').write_text(json.dumps(info,indent=2))
    path.write_text(json.dumps([a for a in history if a['draws']!=draws]+[info],indent=2));print(i,mode,info,flush=True)
if __name__=='__main__':refine(int(sys.argv[1]),sys.argv[2],int(sys.argv[3]) if len(sys.argv)>3 else 1400)
