"""Training-only OOT OU scale check and full-window posterior sensitivity."""
import json,sys
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from koi1_fit import Model,OUT
from koi98_gp import GP
from koi98_scale import gram_likelihood,normalized,quantiles

def fit():
    t=Model('O0');m=t.m
    oot=abs(m.data['DT'])>.75*m.fit.row['NEA_DURATION_HR']/24
    gp=GP('1',oot&t.mask[m.event],SimpleNamespace(model=m));grid=np.zeros(len(m.t))
    def loglike(h):
        a,tau,s=np.exp(h);return gram_likelihood(gp,grid,0.,a,tau,1,s)[0].sum()
    anchor=np.log([45.,8.,1.]);start=loglike(anchor)
    res=minimize(lambda h:start-loglike(h),anchor,bounds=np.log([[1,250],[.5,30],[.75,1.25]]),
                 method='Nelder-Mead',options={'xatol':1e-6,'fatol':1e-6})
    a,tau,s=np.exp(res.x)
    white=gram_likelihood(gp,grid,0.,0,1,1,1)[0].sum()
    (OUT/'ou_oot.json').write_text(json.dumps(dict(amp=a,tau=tau,s=s,n=len(gp.event),success=res.success,
                         delta_oot_loglik=loglike(res.x)-white),indent=2,default=float))
def reweight(label):
    t=Model(label);m=t.m
    noise=json.loads((OUT/'ou_oot.json').read_text());gp=GP('1',target=SimpleNamespace(model=m))
    gp.args[2]=np.ascontiguousarray(gp.args[2]*noise['s'])
    rows=[]
    for side,keep in [('train',t.mask),('all',np.ones(m.n,bool))]:
        with np.load(OUT/f'mh_{label}_{side}.npz') as f:
            ids=np.linspace(0,f['physical'].shape[1]-1,650,dtype=int)
            x=f['native'][:,ids];p=f['physical'][:,ids];oldheld=f['held_loglike'][:,ids]
        weights=[];scores=[]
        for a,pc in zip(x,p):
            ww=[];ll=[]
            for z,point in zip(a,pc):
                v,_,_=t.decode(z,False);grid=m.grid(v,point[8])
                g=gp.logs(grid,point[9],noise['amp'],noise['tau'],1)
                w=m.likelihood(m.terms(grid),point[9])-.5*m.norm
                ww.append((g-w)[keep].sum());ll.append(g[~t.mask].sum())
            weights.append(ww);scores.append(ll)
        weights=np.array(weights);scores=np.array(scores)
        w=normalized(weights.ravel());q=quantiles(p[:,:,0].ravel(),w)
        row=dict(scenario=label,side=side,weight_ess=1/(w@w),max_weight=w.max(),lo95=q[0],lo68=q[1],rho=q[2],hi68=q[3],hi95=q[4],
                 rho_chain_range=np.ptp([quantiles(pc[:,0],normalized(l))[2] for pc,l in zip(p,weights)]))
        if side=='train':
            row.update(log_score=logsumexp(scores+weights)-logsumexp(weights),
                       white_score=logsumexp(oldheld)-np.log(oldheld.size)-.5*m.norm[~t.mask].sum(),
                       score_ess=1/np.sum(normalized((scores+weights).ravel())**2))
        np.savez_compressed(OUT/f'ou_{label}_{side}.npz',physical=p,logweight=weights,native=x,held=scores)
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/f'ou_{label}.csv',index=False)
if __name__=='__main__':
    if len(sys.argv)==1:fit()
    for label in sys.argv[1:]:reweight(label)

