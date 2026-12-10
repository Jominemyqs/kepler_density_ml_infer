"""Independent synthetic validation, with continuous local design prior and full events."""
import ctypes
from time import perf_counter
import numpy as np
import pandas as pd
from numpy.ctypeslib import ndpointer
from scipy.special import logsumexp
from scipy.stats import binomtest
from koi98_gp import GP,OUT,Target,jsonout
from koi98_window_validate import samples
from koi98_gp_prediction import draw

def whiten(a,gap,sigma,kernel,amp,tau):
    fun=ctypes.CDLL(str(OUT/'gp_whiten.so')).gp_whiten
    d=ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    fun.argtypes=[ctypes.c_int]*3+[ctypes.c_double]*2+[d]*4;fun.restype=ctypes.c_double
    a=np.ascontiguousarray(a);out=np.empty_like(a)
    ld=fun(*a.shape,kernel,amp*1e-6,tau,gap,sigma,a,out)
    return out,ld

def run(count=128,bank=8192):
    tic=perf_counter();rng=np.random.default_rng(981327)
    target=Target('98_all');m=target.model;archive=samples('98_all')[1].reshape(-1,10)
    # Local smooth population for repeated known-truth tests, independent truth
    # and integration draws. This design is distinct from the broad real-data prior.
    L=np.linalg.cholesky(np.cov(archive.T))
    def population(n):
        records=[]
        while len(records)<n:
            x=archive[rng.integers(len(archive))]+.08*L@rng.normal(size=10)
            try:v,p,_=target.decode(x)
            except ValueError:continue
            amp,tau=np.exp(rng.uniform(np.log([18.,1.]),np.log([110.,22.])))
            records.append((m.grid(v,p[8]),p,amp,tau))
        return records
    trs=population(2*count); candidates=population(bank)
    rng=np.random.default_rng(689314)
    ids=[int(np.flatnonzero(m.data['order']==order)[0]) for order in range(4)]
    gp=GP('98_all',np.isin(m.event,ids),target)
    times=m.data['DT'][np.isin(m.event,ids)]
    blocks=[np.flatnonzero(gp.event==j) for j in ids]
    basis=[np.polynomial.polynomial.polyvander(gp.args[3][k],m.data['order'][j]) for k,j in zip(blocks,ids)]
    sig=gp.args[2];obs=np.empty((len(sig),len(trs)));truth=[]
    for c,(grid,p,amp,tau) in enumerate(trs):
        kernel=1+c//count;f=np.interp(times,m.t,grid)
        obs[:,c]=f+draw(gp,amp,tau,kernel,rng)+sig*rng.normal(size=len(sig))
        for k,B in zip(blocks,basis):
            obs[k,c]+=(1+f[k])*(B@rng.normal(0,.05,B.shape[1]))+f[k]*rng.normal(0,p[9])
        truth.append([p[0],amp,tau,p[9]])
    probs=np.zeros((3,bank,len(trs)));pars=[]
    for i,(grid,p,amp,tau) in enumerate(candidates):
        f=np.interp(times,m.t,grid)
        pars.append([p[0],amp,tau,p[9]])
        for k,B in zip(blocks,basis):
            A=np.column_stack([.05*(1+f[k,None])*B,p[9]*f[k]])
            inputs=np.column_stack([A,obs[k]-f[k,None]])
            for ker in range(3):
                if ker: w,ld=whiten(inputs,gp.gap[k],sig[k],ker,amp,tau)
                else: w=inputs/sig[k,None];ld=2*np.log(sig[k]).sum()
                b,y=np.split(w,[A.shape[1]],axis=1)
                M=np.eye(A.shape[1])+b.T@b
                rhs=b.T@y
                probs[ker,i]-=.5*(ld+np.linalg.slogdet(M)[1]+np.sum(y*y,axis=0)-np.sum(rhs*np.linalg.solve(M,rhs),axis=0))
    truth=np.array(truth);pars=np.array(pars)
    np.savez_compressed(OUT/'synthetic_bank.npz',loglike=probs,truth=truth,particles=pars,epochs=m.data['epoch'][ids])
    rows=[]
    for c,true in enumerate(truth):
        for ker in (0,1+c//count):
            logw=probs[ker,:,c];w=np.exp(logw-logsumexp(logw))
            for j,param in enumerate(['rho','amp','tau','sd']):
                if ker==0 and j in [1,2]:continue
                ix=np.argsort(pars[:,j]);q=np.interp([.025,.16,.5,.84,.975],np.cumsum(w[ix]),pars[ix,j])
                half_medians=[]
                for sub in (ix[ix%2==0],ix[ix%2==1]):
                    half_medians.append(np.interp(.5,np.cumsum(w[sub])/sum(w[sub]),pars[sub,j]))
                rows.append(dict(case=c,truth_kernel=1+c//count,infer_kernel=ker,param=param,truth=true[j],
                    lo95=q[0],lo68=q[1],median=q[2],hi68=q[3],hi95=q[4],ess=1/(w@w),
                    split_delta_over_halfwidth=abs(half_medians[1]-half_medians[0])/max(1e-10,(q[3]-q[1])/2)))
    df=pd.DataFrame(rows);df.to_csv(OUT/'synthetic_cases.csv',index=False)
    summary=[]
    for (a,b,par),g in df.groupby(['truth_kernel','infer_kernel','param']):
        row=dict(truth_kernel=a,infer_kernel=b,param=par,n=len(g),bias=(g['median']-g.truth).mean(),
                 mean_width68=(g.hi68-g.lo68).mean(),min_ess=g.ess.min(),median_ess=g.ess.median(),
                 split_delta_median=g.split_delta_over_halfwidth.median())
        for level in [68,95]:
            hits=int(((g.truth>=g[f'lo{level}'])&(g.truth<=g[f'hi{level}'])).sum())
            ci=binomtest(hits,len(g)).proportion_ci()
            row.update({f'coverage{level}':hits/len(g),f'lower{level}':ci.low,f'upper{level}':ci.high})
        summary.append(row)
    pd.DataFrame(summary).to_csv(OUT/'synthetic_summary.csv',index=False)
    jsonout('synthetic_design.json',dict(seed=981327,noise_seed=689314,seconds=perf_counter()-tic,events=m.data['epoch'][ids].tolist(),
        samples_per_kernel=count,independent_prior_bank=bank,local_prior='archived native N0 draws convolved with 0.08 covariance-Cholesky Gaussian increments; enforce physical support. Independent log-uniform amplitude 18-110 ppm and scale 1-22 min.'))
if __name__=='__main__':run()

