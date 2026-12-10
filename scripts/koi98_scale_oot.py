"""Out-of-transit joint noise posterior with broad support and prior sensitivity."""
import sys
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import multivariate_t, qmc, norm, chi2
from koi98_scale import OUT,LIMIT,GP,Target,gram_likelihood,normalized,quantiles

def summarize(values,w):
    q=np.array([quantiles(col,w) for col in values.T])
    corr=np.cov(values.T,aweights=w)
    sig=np.sqrt(np.diag(corr));corr=corr/np.outer(sig,sig)
    return q,corr

def prior_weights(phys,base):
    s,a,tau=phys.T
    return {'base':normalized(base),'scale_2pct':normalized(base-.5*(np.log(s)/.02)**2),
            'linear_a_tau':normalized(base+np.log(a*tau))}

def run(kernel):
    t=Target('98_all');m=t.model
    mask=np.abs(m.data['DT'])>.75*m.fit.row['NEA_DURATION_HR']/24
    gp=GP(t.tag,mask,t);grid=np.zeros(len(m.t));n=mask.sum()
    # Work in log parameters, standardizing log s before optimization.
    axes=np.array([.006,.08,.16]);anchor=np.log([1.,52.,12.])
    lo=np.r_[LIMIT[0],np.log([1.,.5])];hi=np.r_[LIMIT[1],np.log([250.,30.])]
    def lp(u):
        h=anchor+axes*u
        if np.any(h<lo) or np.any(h>hi):return -np.inf
        s,a,tau=np.exp(h)
        return gram_likelihood(gp,grid,0.,a,tau,kernel,s)[0].sum()
    offset=lp(np.zeros(3));obj=lambda u:offset-lp(u)
    center=minimize(obj,np.zeros(3),method='Nelder-Mead',options={'xatol':.0001}).x
    H=np.zeros((3,3));step=.025;I=np.eye(3)*step
    for i,v in enumerate(I):
        H[i,i]=(obj(center+v)+obj(center-v)-2*obj(center))/step**2
        for j,b in enumerate(I[:i]):
            H[i,j]=H[j,i]=(obj(center+v+b)-obj(center+v-b)-obj(center-v+b)+obj(center-v-b))/(4*step**2)
    cov=np.linalg.inv(H);L=np.linalg.cholesky(cov)
    phys=[];logw=[]
    for j in range(4):
        u=qmc.Sobol(4,scramble=True,seed=75321+4*kernel+j).random_base2(9)
        z=center+(norm.ppf(u[:,:3])@L.T)/np.sqrt(chi2.ppf(u[:,3:],7)/7)
        lw=np.array([lp(row) for row in z])-multivariate_t.logpdf(z,center,cov,df=7)
        phys.extend(np.exp(anchor+z*axes));logw.extend(lw)
    phys=np.array(phys);lw=np.array(logw);rows=[]
    for prior,w in prior_weights(phys,lw).items():
        q,c=summarize(phys,w);rows.append(dict(kernel=kernel,prior=prior,n_points=int(n),
            ess=1/sum(w*w),corr_sa=c[0,1],corr_stau=c[0,2],corr_atau=c[1,2],
            **{key+suffix:value for key,ci in zip(['s','a','tau'],q) for suffix,value in zip(['025','16','50','84','975'],ci)}))
    np.savez_compressed(OUT/f'oot_N{kernel}.npz',physical=phys,logweight=lw)
    pd.DataFrame(rows).to_csv(OUT/f'oot_N{kernel}.csv',index=False)

if __name__=='__main__':run(int(sys.argv[1]))

