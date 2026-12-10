"""Direct full-window recovery under the broad real-data priors with fresh noise.
Optimize and adapt proposals on each injection, then freeze for independent
importance draws. The injected value initializes the optimizer, never the prior.
"""
import sys
from time import perf_counter
import numpy as np
import pandas as pd
from scipy.optimize import minimize,brentq
from scipy.special import logsumexp
from koi98_gp import GP,OUT,Target,BOUNDS
from koi98_gp_prediction import draw,chain
from koi98_gp_fit import Proposal,FixedProposal,mixture
from koi98_gp_image import FastChart
from koi98_gp_white import weights
from koi98_window_validate import samples

def inject(kernel):
    t=Target('98_all');m=t.model;gp=GP('98_all',target=t)
    _,x,p=samples('98_all');p=p.reshape(-1,10);x=x.reshape(-1,10)
    idx=np.argmin((((p-np.median(p,axis=0))/p.std(0))**2).sum(1))
    theta=x[idx].copy();rho=[215.,265.][kernel-1]
    def residual(zk):
        theta[7]=zk;return t.decode(theta)[1][0]-rho
    theta[7]=brentq(residual,-4,4)
    v,p,_=t.decode(theta);amp,tau=[(54.,13.),(51.,10.5)][kernel-1]
    f=np.interp(m.data['DT'],m.t,m.grid(v,p[8]));group=m.event;rng=np.random.default_rng(250414+kernel)
    coef=(rng.normal(0,.05,(m.n,4))*m.active)[group]
    trend=sum(coef[:,j]*m.u**j for j in range(4))
    flux=f+(1+f)*trend+f*rng.normal(0,p[9],m.n)[group]+draw(gp,amp,tau,kernel,rng)+m.data['FLUX_ERR']*rng.normal(size=len(f))
    m.y=np.ascontiguousarray(flux)
    for j in range(4):m.base[:,7+j]=np.bincount(group,weights=m.w*flux*m.u**j)
    m.base[:,15]=np.bincount(group,weights=m.w*flux**2)
    return GP('98_all',target=t,flux=flux),theta,p,amp,tau

def recover(truthk,fit):
    tic=perf_counter();gp,theta,truth,amp,tau=inject(truthk);m=gp.m;t=gp.target
    rng=np.random.default_rng(89130+truthk*17+fit)
    if fit:_,c=chain(f'98_all_N{fit}');x=c['x'][:,:,:-2]
    else:_,x,_=samples('98_all')
    pool=x[:,::max(1,x.shape[1]//600)].reshape(-1,10)
    chart=FastChart(pool);z,_=chart.chart.transform(pool)
    L=np.linalg.cholesky(np.cov(z.T));center=chart.chart.transform(theta[None,:])[0][0]
    noise_loc=np.log([52.,12.]);noise_scale=np.array([.05,.15])
    def evaluate(u):
        u=np.atleast_2d(u);native,jac=chart.inverse(center+u[:,:10]@L.T)
        hh=noise_loc+u[:,10:]*noise_scale if fit else None
        ll=np.full(len(u),-np.inf)
        for j,row in enumerate(native):
            try:
                v,p,l=t.decode(row);grid=m.grid(v,p[8])
                if fit:
                    h=hh[j]
                    if np.any(h<BOUNDS[:,0]) or np.any(h>BOUNDS[:,1]):continue
                    value=gp.logs(grid,p[9],*np.exp(h),fit).sum()
                else:value=m.likelihood(m.terms(grid),p[9]).sum()-.5*m.norm.sum()
                ll[j]=value+l-jac[j]
            except (OverflowError,ValueError,FloatingPointError):continue
        return ll,native,hh
    d=10+2*bool(fit);zero=np.zeros(d);const=evaluate(zero)[0][0]
    def obj(u):
        l=evaluate(u)[0][0]
        return const-l if np.isfinite(l) else 1e9
    mode=minimize(obj,zero,method='L-BFGS-B',options={'eps':.0005,'maxiter':90,'ftol':1e-10}).x
    eps=.035;E=np.eye(d)*eps;H=np.zeros((d,d));f0=obj(mode)
    for i,v in enumerate(E):
        H[i,i]=(obj(mode+v)+obj(mode-v)-2*f0)/eps**2
        for j in range(i):
            h=E[j];H[i,j]=H[j,i]=(obj(mode+v+h)-obj(mode+v-h)-obj(mode-v+h)+obj(mode-v-h))/(4*eps**2)
    ev,V=np.linalg.eigh(H);cov=(V/np.clip(ev,.06,1000))@V.T
    broad=Proposal(mode,cov*1.35,7);prop=FixedProposal([broad],[1.])
    pool=[];esshist=[]
    for it,n in enumerate([700,1500,2500,6500,16000]):
        z=prop.sample(n,rng);lw=[];pars=[]
        for u in np.array_split(z,1+n//250):
            val,native,hh=evaluate(u);lw.extend(val-prop.logpdf(u))
            for j,row in enumerate(native):
                try:p=t.decode(row)[1]
                except (OverflowError,FloatingPointError,ValueError):p=np.zeros(10)
                pars.append(np.r_[p,np.exp(hh[j])] if fit else p)
        lw=np.array(lw);w=np.exp(lw-logsumexp(lw));esshist.append(1/(w@w))
        if it==3 and esshist[-1]>=400:break
        if it<4:
            pool.append(z[rng.choice(n,2600,p=w)])
            comps,ws=mixture(np.concatenate(pool[-2:]),5247+it)
            prop=FixedProposal([broad,*comps],[.12,*(.88*ws)])
    pars=np.asarray(pars);ok=np.isfinite(lw);q,ess=weights(pars[ok],lw[ok])
    rows=[]
    for j,param,true in [(0,'rho',truth[0]),(8,'fraction',truth[8]),(9,'sd',truth[9])]+([(10,'amp',amp),(11,'tau',tau)] if fit else []):
        split=[weights(pp,ww)[0][j][2] for pp,ww in zip(np.array_split(pars[ok],4),np.array_split(lw[ok],4))]
        a=q[j];rows.append(dict(truth_kernel=truthk,fit_kernel=fit,param=param,truth=true,
                 q025=a[0],q16=a[1],median=a[2],q84=a[3],q975=a[4],draws=n,ess=ess,max_weight=w.max(),
                 batch_median_range=np.ptp(split),seconds=perf_counter()-tic))
    name=f'direct_recovery_truth{truthk}_fit{fit}'
    np.savez_compressed(OUT/(name+'.npz'),physical=pars,log_weight=lw,truth=truth,amp=amp,tau=tau,pilot_ess=esshist[:-1])
    pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False)
    print(name,round(ess),q[0],flush=True)
if __name__=='__main__':recover(*map(int,sys.argv[1:]))

