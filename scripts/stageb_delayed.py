"""Exact delayed-acceptance MCMC for the difficult 98 empirical-fold target.

The inner chain is a fixed-length composition of the same reversible mixture kernel.
The outer correction restores the actual-time empirical likelihood.
"""
import json,time
import numpy as np
from koi97_ablate import diagnostics
from population_model import HostModel
from stageb_empirical import Empirical
from stageb_sampler import OUT,PILOT

def run():
    k=10264660;coarse=HostModel(k,'source');fine=Empirical(k,'fold');rng=np.random.default_rng(8879)
    files=[PILOT/'refined'/f'{k}_source.npz',OUT/'chains'/f'E_{k}_fold.npz']
    pool=[]
    for f in files:
        with np.load(f) as d:pool.append(d['x'][:,::9].reshape(-1,coarse.dim))
    pool=np.vstack(pool);d=coarse.dim
    s=np.argsort(pool[:,3]);state=pool[s[(len(pool)*np.array([.03,.33,.66,.97])).astype(int)]].copy()
    lp=np.array([coarse.logp(v) for v in state])
    correction=np.array([fine.logp(v) for v in state])-lp
    scales=pool.std(0);groups=[[1,2],[6,7],[8],[5],[0,3,4],list(range(d))]
    hist=[];status=[];outer=0;inner=0;tic=time.perf_counter()
    for end in [1000,3000,7000,12000]:
        for _ in range(end-len(hist)):
            trial=state.copy();lt=lp.copy()
            for j in range(14):
                # Independent random kernel choices ensure the power remains reversible.
                a,b=rng.integers(len(pool),size=(2,4))
                shift=pool[a]-pool[b]
                if rng.random()<.5:
                    use=groups[rng.integers(len(groups))]
                    mask=np.zeros(d);mask[use]=1;shift*=mask
                else:
                    shift+=rng.normal(size=(4,d))*.015*scales
                y=trial+shift*rng.choice([.065,.18,.43,.85],size=(4,1))
                sy=np.array([coarse.logp(v) for v in y]);take=np.log(rng.random(4))<sy-lt
                trial[take]=y[take];lt[take]=sy[take];inner+=take.sum()
            cy=np.array([fine.logp(v) for v in trial])-lt;take=np.log(rng.random(4))<cy-correction
            state[take]=trial[take];lp[take]=lt[take];correction[take]=cy[take];outer+=take.sum()
            hist.append(state.copy())
        x=np.stack(hist[200:],axis=1);p=np.array([[coarse.decode(v)[1] for v in c] for c in x])
        R,E=diagnostics(np.concatenate([x,p],axis=2));ok=bool(np.all(R<=1.01) and min(E)>=400)
        status.append([end,float(max(R)),float(min(E))])
        if ok:break
    tag=OUT/'chains'/f'E_{k}_delayed'
    np.savez_compressed(tag.with_suffix('.npz'),x=x,physical=p)
    tag.with_suffix('.json').write_text(json.dumps(dict(passed=ok,rhat=float(max(R)),ess=float(min(E)),steps=end,seed=8879,
        outer_accept=outer/(end*4),inner_accept=inner/(end*4*14),seconds=time.perf_counter()-tic,history=status),indent=2))
if __name__=='__main__':run()
