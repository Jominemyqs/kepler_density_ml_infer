"""Paired importance sensitivity to the scale of pre-detrend polynomial effects."""
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from koi98_window import OUT
from koi98_window_mcmc import Target
from koi98_window_validate import samples
from stellar_scoring import weighted_quantiles

def compare():
    _,x,p=samples('98_all'); t=Target('98_all')
    idx=np.linspace(0,x.shape[1]-1,256,dtype=int)
    rho=p[:,idx,0].ravel(); draws=x[:,idx].reshape(len(rho),-1)
    scales=[.025,.05,.10]; ll=[]
    for q in draws:
        v,p,_=t.decode(q);grid=t.model.grid(v,p[8])
        ll.append([t.model.likelihood(t.model.terms(grid,s),p[-1]).sum() for s in scales])
    ll=np.asarray(ll);out=[]
    for j,s in enumerate(scales):
        delta=ll[:,j]-ll[:,1];w=np.exp(delta-logsumexp(delta))
        Q=weighted_quantiles(rho,w)
        out.append(dict(baseline_coefficient_sd=s,weight_ess_fraction=1/(len(w)*sum(w*w)),
                        q16=Q[1],median=Q[2],q84=Q[3],change_from_paired_median=Q[2]-weighted_quantiles(rho,np.ones(len(rho)))[2]))
    pd.DataFrame(out).to_csv(OUT/'baseline_prior_check.csv',index=False)
if __name__=='__main__':compare()
