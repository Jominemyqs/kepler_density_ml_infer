"""Hybrid independent and local MH; exact target, fixed pilot, extend to mixing gate."""
import sys
import json
from time import perf_counter
import numpy as np
from scipy.special import logsumexp
from koi98_gp_fit import GP,OUT,Target,BOUNDS,FixedProposal,Transport,mixture,diagnostics,imaging_logratio,jsonout,NAMES
from koi98_gp_prediction import chain

def run(tag,kernel,image=False,limit=16000):
    label=f'{tag}_N{kernel}'+('_image' if image else '')
    for complete in OUT.glob(label+'_*.json'):
        if complete.stem[len(label)+1:].isdigit() and json.loads(complete.read_text()).get('passed'):
            return
    pilot=OUT/f'{label}_1500.npz'
    if not pilot.exists() and image:pilot=OUT/f'{tag}_N{kernel}_1500.npz'
    tic=perf_counter();seed=13417+sum(ord(c)*(i+1) for i,c in enumerate(label));rng=np.random.default_rng(seed)
    source=np.load(pilot)['x']
    pool=source[:,::2].reshape(-1,source.shape[-1]);chart=Transport(pool[:,:-2])
    zz,_=chart.transform(pool[:,:-2]);hc=pool[:,-2:].mean(0);hs=pool[:,-2:].std(0)
    z=np.c_[zz,(pool[:,-2:]-hc)/hs]
    prop=FixedProposal(*mixture(z,seed))
    target=Target(tag);m=target.model;gp=GP(tag,target.mask[m.event],target)
    def score(x):
        h=x[-2:]
        if np.any(h<BOUNDS[:,0]) or np.any(h>BOUNDS[:,1]):return -np.inf
        try:
            v,p,lp=target.decode(x[:-2]);ll=gp.logs(m.grid(v,p[8]),p[9],*np.exp(h),kernel)
            return ll[gp.events].sum()+lp+(imaging_logratio(p) if image else 0.)
        except (ValueError,OverflowError,FloatingPointError):return -np.inf
    def q(x):
        z,j=chart.transform(x[:,:-2])
        return prop.logpdf(np.c_[z,(x[:,-2:]-hc)/hs])+j
    cur=source[:,0].copy();lp=np.array([score(x) for x in cur])
    logq=q(cur);history=[];accepted=np.zeros(2);steps=0
    # Symmetric differences of a fixed pilot pool require no proposal density.
    for end in [1200,2400,4800,9600,16000]:
        if end>limit:return
        key=OUT/f'{label}_{100000+end}.json'
        if key.exists() and json.loads(key.read_text())['passed']:return
        while steps<end:
            size=min(100,end-steps);zp=prop.sample(4*size,rng)
            xp=np.c_[chart.transform(zp[:,:-2],inverse=True),hc+hs*zp[:,-2:]]
            qp=q(xp).reshape(size,4);xp=xp.reshape(size,4,-1)
            for j in range(size):
                x=xp[j];ll=np.array([score(row) for row in x])
                take=np.log(rng.random(4))<ll-lp+logq-qp[j]
                cur[take]=x[take];lp[take]=ll[take];logq[take]=qp[j,take];accepted[0]+=take.sum()
                d=pool[rng.integers(len(pool),size=4)]-pool[rng.integers(len(pool),size=4)]
                x=cur+rng.choice([.15,.35,.60],size=(4,1))*d
                ll=np.array([score(row) for row in x])
                take=np.log(rng.random(4))<ll-lp
                cur[take]=x[take];lp[take]=ll[take];accepted[1]+=take.sum()
                history.append(cur.copy())
                # Recompute q in batches is unsafe for local MH; cache current q exactly.
                if take.any():logq[take]=q(cur[take])
            steps+=size
        x=np.stack(history[200:],axis=1);dim=x.shape[-1]
        p=np.array([np.r_[target.decode(u[:-2])[1],np.exp(u[-2:])] for u in x.reshape(-1,dim)]).reshape(4,-1,12)
        active=np.ptp(p,axis=(0,1))>0;R,E=diagnostics(np.concatenate([x,p[:,:,active]],axis=2))
        info=dict(tag=tag,kernel=kernel,label=label,steps=100000+end,sweeps=end,seed=seed,seconds=perf_counter()-tic,
            max_rhat=max(R),min_ess=float(np.min(np.nan_to_num(E,nan=0.0))),rho_ess=E[dim],passed=bool(max(R)<=1.01 and float(np.min(np.nan_to_num(E,nan=0.0)))>=400),
            accept=(accepted/(4*end)).tolist(),names=NAMES+['amp_ppm','scale_min'],
            chain_rho_medians=np.median(p[:,:,0],axis=1).tolist(),quantiles=np.quantile(p,[.025,.16,.5,.84,.975],axis=(0,1)).T.tolist())
        np.savez_compressed(key.with_suffix('.npz'),x=x,physical=p);jsonout(key.name,info)
        print(label,end,round(max(R),4),int(float(np.min(np.nan_to_num(E,nan=0.0)))),flush=True)
        if info['passed']:return
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),'--imaging' in sys.argv,2400 if '--pilot-only' in sys.argv else 16000)

