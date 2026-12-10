"""Correct rare-weight sticking with global i-SIR and local symmetric Metropolis moves."""
import json
import sys
from time import perf_counter
import numpy as np
from scipy.special import logsumexp
from stellar_mcmc import Transport
from koi97_bench_refine import mixture
from koi97_ablate import diagnostics
from koi98_window_mcmc import Target, FixedProposal, NAMES
from koi98_window import OUT, LEVELS

def refine(tag,blocks=1500):
    key=f'hybrid{blocks}';path=OUT/f'{tag}_{key}.json'
    if path.exists():return json.loads(path.read_text())
    target=Target(tag);start=perf_counter();seed=73000+sum(map(ord,tag))+blocks
    rng=np.random.default_rng(seed)
    pool=[];sources=[]
    for n in ([2400,4300] if target.zero else [2400,4300,7500]):
        f=OUT/f'{tag}_{n}.npz'
        if f.exists():
            a=np.load(f)['x'];pool.append(a[:,::max(1,a.shape[1]//1400)].reshape(-1,a.shape[-1]))
            sources.append(f.name)
    pool=np.concatenate(pool)
    chart=Transport(pool);z,_=chart.transform(pool)
    direct=FixedProposal(*mixture(pool,seed,intensity=True))
    mapped=FixedProposal(*mixture(z,seed+1))
    def logq(x):
        z,j=chart.transform(x)
        return np.logaddexp(np.log(.4)+direct.logpdf(x),np.log(.6)+mapped.logpdf(z)+j)
    batch=6;size=blocks*4*batch
    xprop=direct.sample(size,rng);mask=rng.random(size)<.6
    xprop[mask]=chart.transform(mapped.sample(sum(mask),rng),inverse=True)
    ratios=np.array([target.lp(x) for x in xprop])-logq(xprop)
    ratios=ratios.reshape(blocks,4,batch);xprop=xprop.reshape(blocks,4,batch,-1)
    current=pool[rng.integers(len(pool),size=4)].copy()
    lp=np.array([target.lp(v) for v in current]);record=[];global_moves=local_moves=0
    for j in range(blocks):
        w=np.column_stack([lp-logq(current), ratios[j]])
        for g in range(4):
            choice=rng.choice(batch+1,p=np.exp(w[g]-logsumexp(w[g])))
            if choice:
                current[g]=xprop[j,g,choice-1]
                lp[g]=target.lp(current[g]);global_moves+=1
        for step in range(4):
            delta=pool[rng.integers(len(pool),size=4)]-pool[rng.integers(len(pool),size=4)]
            proposed=current+rng.choice([.13,.3,.6,1.],size=(4,1))*delta
            ll=np.array([target.lp(v) for v in proposed])
            take=np.log(rng.random(4))<ll-lp
            lp[take]=ll[take];current[take]=proposed[take];local_moves+=sum(take)
        if j>=blocks//6:record.append(current.copy())
    x=np.stack(record,axis=1);d=x.shape[-1]
    p=np.array([target.decode(v)[1] for v in x.reshape(-1,d)]).reshape(4,-1,10)
    active=np.ptp(p,axis=(0,1))>0
    r,e=diagnostics(np.concatenate([x,p[:,:,active]],axis=2))
    info=dict(tag=tag,seed=seed,steps=key,retained=x.shape[1],max_rhat=float(max(r)),min_ess=float(min(e)),
        rho_ess=float(e[d]),chain_medians=np.median(p[:,:,0],axis=1).tolist(),passed=bool(max(r)<=1.01 and min(e)>=400),
        global_moves=global_moves/(4*blocks),local_moves=local_moves/(16*blocks),pilot_files=sources,
        seconds=perf_counter()-start,epochs=int(target.mask.sum()),points=int(sum(target.mask[target.model.event])),
        columns=NAMES,quantiles=np.quantile(p,LEVELS,axis=(0,1)).T.tolist())
    np.savez_compressed(OUT/f'{tag}_{key}.npz',x=x,physical=p)
    path.write_text(json.dumps(info,indent=2))
    print(tag,info['max_rhat'],info['min_ess'],info['quantiles'][0],flush=True)
    return info
if __name__=='__main__':refine(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 1500)
