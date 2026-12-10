"""Single-design exact-MH cost control on archived KOI-97 R1, separate from host fits."""
import json
from time import perf_counter
import numpy as np
import torch
from population_data import OUT
from koi97_projection import Projection
from koi97_bench_neural import Neural, decode
from koi97_bench_refine import intensity_coords,intensity_decode,mixture
from koi97_bench_transport import Triangular
from koi97_expanded import orbit,physical_samples
from koi97_ablate import diagnostics
from koi98_window_mcmc import FixedProposal

def run(method):
    rng=np.random.default_rng(780341)
    t=perf_counter()
    s=Projection('R1');y=s.real;emb=s.embed(y)
    pool=(Neural(s,'MDN').sample(y,emb,4096,802134) if method=='MDN' else
          decode(s,emb,rng.standard_normal((4096,9))))
    # Both proposals are fitted, normalized t mixtures in identical chart families.
    # Neural samples only inform the proposal. Invalid inverse images get zero target.
    pool,_=intensity_coords(s,None,pool)
    chart=Triangular(pool);z,_=chart.transform(pool)
    prop=FixedProposal(*mixture(z,782169))
    setup=perf_counter()-t
    def candidates(n):
        z=prop.sample(n,rng)
        raw=chart.transform(z,inverse=True);v=intensity_decode(s,None,raw)
        with np.errstate(invalid='ignore',over='ignore'):
            lr,h,k,_=orbit(s.row,v)
            ok=np.isfinite(v).all(1)&(v>s.raw.lo).all(1)&(v<s.raw.hi).all(1)&(lr>2.1)&(lr<3.4)&(np.hypot(h,k)<1)
        ratio=np.full(n,-np.inf)
        if ok.any():
            coords,j=intensity_coords(s,None,v[ok]);z,jc=chart.transform(coords)
            q=prop.logpdf(z)+jc+j
            ids=np.flatnonzero(ok)
            for i,logq in zip(ids,q):
                try:ratio[i]=s.loglike(v[i],y)-.5*sum(v[i,5:7]**2)-logq
                except ValueError:pass
        return v,ratio
    # Initial states from a separate proposal batch.
    state=[];r=[]
    while len(r)<4:
        v,ratio=candidates(16)
        for i in np.flatnonzero(np.isfinite(ratio))[:4-len(r)]:
            state.append(v[i]);r.append(ratio[i])
    state=np.array(state);r=np.array(r);chain=[];accepted=0
    for n in [500,1000,2000,4000,6000]:
        add=n-len(chain)
        draws,rr=candidates(4*add)
        for trial,score,u in zip(draws.reshape(-1,4,9),rr.reshape(-1,4),np.log(rng.random((add,4)))):
            take=u<score-r
            state[take]=trial[take];r[take]=score[take];accepted+=take.sum()
            chain.append(state.copy())
        x=np.stack(chain[200:],axis=1)
        phys=physical_samples(s.row,x.reshape(-1,9)).reshape(x.shape)
        rh,ess=diagnostics(phys);passed=bool(max(rh)<=1.01 and min(ess)>=400)
        if passed or n==6000:break
    info=dict(method=method,generator='intensity + triangular + global/local Student t',seed=780341,
        setup_s=setup,total_online_s=perf_counter()-t,steps=n,accept=accepted/(4*n),min_ess=float(min(ess)),
        max_rhat=float(max(rh)),passed=passed,rho=np.quantile(phys[:,:,0],[.16,.5,.84]).tolist())
    (OUT/f'hybrid_{method}.json').write_text(json.dumps(info,indent=2))
    np.savez_compressed(OUT/f'hybrid_{method}.npz',x=x)
    print(info,flush=True)

if __name__=='__main__':
    torch.set_num_threads(1)
    for method in ['analytic','MDN']:run(method)
