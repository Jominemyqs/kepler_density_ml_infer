"""Simulate held events in raw-flux space as a check on the full Gaussian fold covariance."""
import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
from scipy.stats import chi2
from stageb_windows import EventTarget
from stageb_sampler import OUT

def run():
    rows=[]
    rng=np.random.default_rng(663112)
    for k in (5780885,10264660):
        m=EventTarget(k,'full','test');w=m.win;d=w.data
        with np.load(OUT/'chains'/f'A_{k}_full.npz') as f:x=f['x'][0,500]
        v,p,_=m.decode(x);sd=p[-1];g=w.grid(v[0],p[3]);F=1+np.interp(d['DT'],w.t,g)
        mu,C=m.fold.moments(g,sd);L=np.linalg.cholesky(C)
        U=F[:,None]*w.u[:,None]**np.arange(4)*w.active[w.event]*.05
        weight=d['FLUX_DET_ERR']**-2;b=d['bin'];den=np.bincount(b,weights=weight)
        W=weight/den[b]/d['TREND'];res=[]
        for _ in range(512):
            beta=rng.normal(size=(w.n,4));delta=rng.normal(size=w.n)*sd
            y=F+np.sum(U*beta[w.event],axis=1)+(F-1)*delta[w.event]+d['FLUX_ERR']*rng.normal(size=len(F))
            res.append(np.bincount(b,weights=W*y)-mu)
        z=solve_triangular(L,np.array(res).T,lower=True).T;Q=(z*z).sum(1);tails=chi2.sf(Q,len(mu))
        rows.append(dict(host=m.host.cfg['host'],seed=663112,replicates=len(z),df=len(mu),mean_Q=Q.mean(),
            theoretical_se_mean_Q=np.sqrt(2*len(mu)/len(z)),two_tail_flag_fraction=np.mean((tails<.025)|(tails>.975)),
            median_p=np.median(tails),max_abs_standardized_mean=abs(z.mean(0)).max()))
    pd.DataFrame(rows).to_csv(OUT/'raw_to_fold_check.csv',index=False)
if __name__=='__main__':run()
