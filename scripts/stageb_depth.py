"""Profile the depth-scale likelihood at common physical draws from the full fits."""
import numpy as np
import pandas as pd
from scipy.linalg import eigh,cho_solve
from scipy.special import logsumexp
from stageb_windows import EventTarget
from stageb_sampler import OUT
from stageb_assess import take

def run():
    rows=[];summary=[]
    for k in [5780885,10264660]:
        m=EventTarget(k,'full');x,_,_=take(OUT/'chains'/f'A_{k}_full.npz',12)
        ls=np.linspace(-8,-2,241);sd=np.exp(ls)
        for idx,s in enumerate(x):
            v,p,_=m.decode(s);g=m.win.grid(v[0],p[3]);terms=m.win.terms(g)
            base,a,G=terms
            full=-.5*(np.log1p(sd[:,None]**2*G)-sd[:,None]**2*a*a/(1+sd[:,None]**2*G)).sum(1)
            mu,C=m.fold.moments(g,0)
            _,C1=m.fold.moments(g,1.)
            lam,V=eigh(C1-C,C);lam=np.maximum(0,lam)
            z=V.T@(m.fold.y-mu)
            folded=-.5*(np.log1p(sd[:,None]**2*lam)+z**2/(1+sd[:,None]**2*lam)).sum(1)
            for rep,ell in [('fold',folded),('full',full)]:
                weight=np.exp(ell-max(ell));cdf=np.r_[0,np.cumsum((weight[1:]+weight[:-1])*.5)];cdf/=cdf[-1]
                q=np.exp(np.interp([.16,.5,.84],cdf,ls));host=m.host.cfg['host']
                summary.append(dict(host=host,rep=rep,draw=idx,sd16=q[0],sd50=q[1],sd84=q[2],
                                    log_likelihood_span=np.ptp(ell),log_width=np.log(q[2]/q[0])))
                for l,vv in zip(ls[::4],(ell-max(ell))[::4]):
                    rows.append(dict(host=host,rep=rep,draw=idx,ln_sd=l,relative_loglike=vv))
    pd.DataFrame(rows).to_csv(OUT/'depth_profiles.csv',index=False);pd.DataFrame(summary).to_csv(OUT/'depth_conditional.csv',index=False)
if __name__=='__main__':run()
