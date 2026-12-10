"""Conditional event-depth checks and integration sensitivity across the orbital scenarios."""
import json
from types import SimpleNamespace
import batman
import numpy as np
import pandas as pd
from scipy.stats import chi2
from koi1_fit import Model,OUT
from koi98_gp import GP
from koi98_scale import normalized,quantiles

def depth_check(label,model_factory=Model,output=OUT):
    red=label.endswith('ou')
    base=label[:-2] if red else label
    t=model_factory(base);m=t.m
    if red:
        noise=json.loads((output/'ou_oot.json').read_text())
        gp=GP('1',target=SimpleNamespace(model=m))
        gp.args[2]=np.ascontiguousarray(gp.args[2]*noise['s'])
    rows=[]
    for side in ('train','all'):
        with np.load(output/f'{"ou" if red else "mh"}_{base}_{side}.npz') as f:
            native=f['native']
            prob=normalized(f['logweight'].ravel()) if red else np.full(native.shape[:2],1/native[:,:,0].size).ravel()
        keep=np.ones(m.n,bool) if side=='all' else ~t.mask
        z=native.reshape(-1,native.shape[-1])
        positions=(np.arange(192)+.5)/192
        indices=np.searchsorted(np.cumsum(prob),positions)
        vals=[]
        for i in indices:
            v,p,_=t.decode(z[i],False);grid=m.grid(v,p[8])
            _,a,g=gp.terms(grid,noise['amp'],noise['tau'],1) if red else m.terms(grid)
            # Independent whitened transit-depth projections, integrated over baseline and depth.
            valid=keep & (g>1.e-12)
            stat=np.sum(a[valid]**2/(g[valid]*(1+p[9]**2*g[valid])))
            vals.append(chi2.sf(stat,valid.sum()))
        rows.append(dict(scenario=label,side='all' if side=='all' else 'holdout',
                         n=int(valid.sum()),depth_tail_mean=np.mean(vals),
                         depth_tail_q05=np.quantile(vals,.05),depth_tail_q95=np.quantile(vals,.95)))
    return rows

def fine_check(label,model_factory=Model,output=OUT):
    t=model_factory(label);fine=model_factory(label,step=9)
    m=t.m;n=fine.m
    n.transit.model=batman.TransitModel(n.transit.p,n.t,supersample_factor=11,
                                       exp_time=58.8488/86400*(1-1/11))
    with np.load(output/f'mh_{label}_all.npz') as f:
        z=f['native'][:,::max(1,f['native'].shape[1]//128)]
    weights=[];rho=[];flux=[]
    for x in z.reshape(-1,z.shape[-1]):
        v,p,_=t.decode(x,False);a=m.grid(v,p[8]);b=n.grid(v,p[8])
        weights.append(np.sum(n.likelihood(n.terms(b),p[9])-m.likelihood(m.terms(a),p[9])))
        flux.append(np.max(abs(np.interp(n.t,m.t,a)-b))*1e6);rho.append(p[0])
    w=normalized(np.array(weights));q=quantiles(np.array(rho),w);ref=np.quantile(rho,[.025,.16,.5,.84,.975])
    return dict(scenario=label,n=len(w),ess_fraction=1/(len(w)*(w@w)),rho_shift=q[2]-ref[2],
                width68_shift=(q[3]-q[1]-ref[3]+ref[1])/2,max_flux_difference_ppm=max(flux))

if __name__=='__main__':
    import sys
    if sys.argv[1]=='depth':
        for label in sys.argv[2:]:
            pd.DataFrame(depth_check(label)).to_csv(OUT/f'depth_{label}.csv',index=False)
    else:
        pd.DataFrame([fine_check(j) for j in sys.argv[2:]]).to_csv(OUT/'exposure_check.csv',index=False)

