"""Controlled circular density recovery at actual LC timestamps, with exact Gaussian nuisance integration."""
import json
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from lc_design import OUT,PREV,axis,signal
from population_data import EXPOSURE,OUT as PILOT
from stageb_windows import release
from model import scaled_axis


def settings(model):
    return np.array([.05,.05,.05,.05] if model=='M0' else [.05,.002,0.,0.])


def curve(t,p,l,b):
    P=p['NEA_PERIOD'];step=EXPOSURE['LC']/86400
    sub=(t[:,None]+step*((np.arange(31)+.5)/31-.5)).ravel()
    return signal(sub,P,scaled_axis(l,P),b,p['NEA_ROR']).reshape(-1,31).mean(1)


def design(h,p):
    data=h[p['tag']].data
    seg=h['SEGMENTS'].data
    order={s['EPOCH']:int(s['POLY_ORDER']) for s in seg[(seg['KOI']==p['tag'])&seg['USED']]}
    with np.load(PILOT/'observations'/(p['koi']+'.npz')) as f:
        fit=f['epoch'][f['split']==1]
    ids=fit[np.linspace(0,len(fit)-1,8,dtype=int)]
    events=[]
    for i in ids:
        mask=(data['EPOCH']==i)&(data['FLAG']==0)&(abs(data['DT'])<p['window'])
        t=data['DT'][mask].astype(float);s=data['FLUX_ERR'][mask].astype(float)
        B=(t[:,None]/p['release_width'])**np.arange(4)*(np.arange(4)<=order[i])
        events.append((int(i),t,s,B))
    return events


def simulate(p,events,rng,lo,hi,n=128):
    logr=rng.uniform(lo,hi,n);b=rng.choice([.25,.75],n)
    sd=np.exp(rng.uniform(-8,-2,n))
    obs={'M0':[],'M1':[]}
    for _,t,s,B in events:
        f=np.array([curve(t,p,l,bi) for l,bi in zip(logr,b)])
        z=rng.normal(size=(n,4))
        base=f*(1+rng.normal(size=n)[:,None]*sd[:,None])+rng.normal(size=f.shape)*s
        for model in obs:
            trend=(z*settings(model))@B.T
            obs[model].append(base+(1+f)*trend)
    return logr,b,sd,obs


def posterior(p,events,observations,lo,hi,nr,ns,model):
    # Midpoint quadrature uniform in physical log-density and log depth dispersion.
    edges=np.linspace(lo,hi,nr+1);grid=(edges[1:]+edges[:-1])/2
    v=np.exp(2*(-8+(np.arange(ns)+.5)*6/ns))
    count=len(observations[0]);marginal=[]
    for impact in [.25,.75]:
        ll=np.zeros((nr,ns,count))
        for (_,t,s,B),y in zip(events,observations):
            cur=np.array([curve(t,p,l,impact) for l in grid])
            mu=cur/s
            A=(1+cur[:,:,None])*(B*settings(model)/s[:,None])[None,:,:]
            L=np.linalg.cholesky(np.eye(len(t))+A@A.transpose(0,2,1))
            inv=np.linalg.inv(L)
            res=inv@(y.T[None,:,:]/s[None,:,None]-mu[:,:,None])
            d=(inv@mu[:,:,None])[:,:,0]
            base=(res*res).sum(1)+2*np.log(np.diagonal(L,axis1=1,axis2=2)).sum(1)[:,None]
            a=np.einsum('gi,gic->gc',d,res)
            denom=1+(d*d).sum(1)[:,None]*v
            ll-=.5*(base[:,None,:]+np.log(denom)[:,:,None]-(v/denom)[:,:,None]*a[:,None,:]**2)
        marginal.append(logsumexp(ll,axis=1))
    logw=logsumexp(marginal,axis=0)
    cdf=np.vstack([np.zeros(count),np.exp(logw-logsumexp(logw,axis=0)).cumsum(0)])
    return np.array([10**np.interp([.025,.16,.5,.84,.975],c,edges) for c in cdf.T])


def run():
    rows=[]; checks=[]
    audit=pd.read_csv(PREV/'selection.csv')
    with release() as hd:
        for host in [421,809,929]:
            k=int(audit.loc[audit.host==host,'kic'].item())
            p=json.loads((PILOT/'config'/f'{k}.json').read_text())['planets'][0]
            events=design(hd,p);P=p['NEA_PERIOD']
            center=3*np.log10(axis(P,p['NEA_DURATION_HR']/24,.5,p['NEA_ROR'])/scaled_axis(0,P))
            lo,hi=center-.22,center+.22
            truth,b,sd,ys=simulate(p,events,np.random.default_rng(20261208+host),lo,hi)
            for fitted in ['M0','M1']:
                # Common design matrices and Gaussian solves across both generating scenarios.
                y=[np.concatenate(pair) for pair in zip(ys['M0'],ys['M1'])]
                q=posterior(p,events,y,lo,hi,181,24,fitted)
                idx=np.r_[0:16,128:144]
                fine=posterior(p,events,[v[idx] for v in y],lo,hi,362,48,fitted)
                checks.append(dict(host=host,fit=fitted,cases=len(idx),
                    max_median_shift_halfwidth=np.max(abs(q[idx,2]-fine[:,2])/((fine[:,3]-fine[:,1])/2)),
                    max_width_ratio_error=np.max(abs((q[idx,3]-q[idx,1])/(fine[:,3]-fine[:,1])-1))))
                for i,z in enumerate(q):
                    j=i%128;rho=10**truth[j]
                    rows.append(dict(host=host,epochs=' '.join(str(e[0]) for e in events),case=j,
                        generator='M0' if i<128 else 'M1',fitted=fitted,logrho_lo=lo,logrho_hi=hi,
                        truth=rho,b=b[j],sd=sd[j],rho025=z[0],rho16=z[1],rho50=z[2],rho84=z[3],rho975=z[4],
                        inside68=z[1]<=rho<=z[3],inside95=z[0]<=rho<=z[4],error=z[2]-rho,width68=z[3]-z[1]))
    pd.DataFrame(rows).to_csv(OUT/'synthetic.csv',index=False)
    pd.DataFrame(checks).to_csv(OUT/'quadrature.csv',index=False)

if __name__=='__main__':run()

