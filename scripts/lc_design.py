"""Flux-blind cadence diagnostics at a catalog-duration circular reference transit."""
import json
import sys
from pathlib import Path
import batman
import numpy as np
import pandas as pd
from population_data import EXPOSURE, OUT as PILOT
from stageb_windows import release

OUT=PILOT.parent/'lc_identifiability'
PREV=PILOT.parent/'prospective_uq'
DEV=(97,421,809,929)


def axis(period,duration,b,r):
    return np.sqrt(b*b+((1+r)**2-b*b)/np.sin(np.pi*duration/period)**2)


def signal(t,period,a,b,r):
    p=batman.TransitParams()
    p.t0=0.;p.per=period;p.rp=r;p.a=a;p.inc=np.degrees(np.arccos(b/a))
    p.ecc=0.;p.w=90.;p.limb_dark='quadratic';p.u=[.35,.2]
    return batman.TransitModel(p,np.ascontiguousarray(t)).light_curve(p)-1


def response(t,p,sub=15):
    P=p['NEA_PERIOD'];T=p['NEA_DURATION_HR']/24;r=p['NEA_ROR']
    # Invalid catalog geometry has no reliable b point. Flag and use a documented fiducial.
    cat=p['NEA_IMPACT'];valid=np.isfinite(cat) and 0.01<cat<1+r-.01
    b=cat if valid else .5
    exp=EXPOSURE[p['cadence']]/86400
    tt=(t[:,None]+exp*((np.arange(sub)+.5)/sub-.5)).ravel()
    def model(v,rad):
        return signal(tt,P,axis(P,T*np.exp(v),rad,r),rad,r).reshape(-1,sub)
    d=model(0,b)
    J=np.stack([d,(model(0,b+.003)-model(0,b-.003))/.006,
                (model(.001,b)-model(-.001,b))/.002],axis=-1)
    a=axis(P,T,b,r)
    T23=P/np.pi*np.arcsin(np.sqrt(max(0.,(1-r)**2-b*b)/(a*a-b*b)))
    return J,(T-T23)/2,valid


def oot_information(t,s):
    """Local Gaussian covariance Fisher after accounting for unknown amplitude and white scale."""
    if len(t)<3:return 0.
    # At most 16 adjacent samples per wing, nearest transit first.
    dt=abs(t[:,None]-t)
    tau=30/1440
    A=np.median(s)**2*np.exp(-dt/tau)
    W=np.diag(s*s)
    # Random intercept also contributes to the forecast covariance.
    K=W+A+.05**2
    L=np.linalg.cholesky(K)
    def whiten(D):
        H=np.linalg.solve(L,D)
        return np.linalg.solve(L,H.T).ravel()
    S=np.array([whiten(2*W),whiten(2*A),whiten(A*dt/tau)])
    residual=S[-1]-np.linalg.lstsq(S[:2].T,S[-1],rcond=None)[0]@S[:2]
    return .5*residual@residual


def event_metrics(t,s,p):
    T=p['NEA_DURATION_HR']/24;exp=EXPOSURE[p['cadence']]/86400
    js,ing,valid=response(t,p)
    j=js.mean(axis=1);w=s**-2
    f=j[:,0]
    depth_weights=w*f*f
    neff=depth_weights.sum()**2/(depth_weights@depth_weights) if depth_weights.any() else 0.
    raw=np.einsum('nis,n->s',js**2,w)/js.shape[1]
    integ=(j*j*w[:,None]).sum(0)
    # Schur complement for unknown local intercept and slope at the reference transit.
    B=np.column_stack([1+f,(1+f)*t/p['release_width']])
    G=j.T@(w[:,None]*j)
    cross=B.T@(w[:,None]*j)
    F=G-cross.T@np.linalg.solve(B.T@(w[:,None]*B)+np.eye(2)/.05**2,cross)
    def overlap(lo,hi):
        return np.clip(np.minimum(t+exp/2,hi)-np.maximum(t-exp/2,lo),0,exp)
    li=overlap(-T/2,-T/2+ing).sum()/ing
    ri=overlap(T/2-ing,T/2).sum()/ing
    oot=(abs(t)-exp/2>=.75*T)
    left=np.flatnonzero(oot&(t<0));right=np.flatnonzero(oot&(t>0))
    close=np.r_[left[-16:],right[:16]]
    z=.01**2*max(F[0,0],0)
    return dict(n=len(t),n_inner=sum(abs(t)+exp/2<=T/2),n_eff=neff,
        ingress=min(li,1.),egress=min(ri,1.),ingress_exp=ing/exp,
        oot_left=len(left),oot_right=len(right),oot_gap_min=np.min(abs(t[oot]))*1440 if oot.any() else np.nan,
        oot_spacing_min=np.median(np.diff(t[oot]))*1440 if sum(oot)>1 else np.nan,
        oot_adjacent=sum(oot[:-1]&oot[1:]&(np.diff(t)<1.5*exp)),
        depth_info=F[0,0],impact_info=F[1,1],duration_info=F[2,2],
        conditional_duration_info=max(0,F[2,2]-F[2,:2]@np.linalg.pinv(F[:2,:2])@F[:2,2]),
        duration_efficiency=integ[2]/raw[2] if raw[2]>0 else np.nan,
        impact_efficiency=integ[1]/raw[1] if raw[1]>0 else np.nan,
        depth_scatter_info=2*(z/(1+z))**2,log_tau_info=oot_information(t[close],s[close]),
        catalog_b_valid=valid,adequate=neff>=3 and li>=.5 and ri>=.5 and min(len(left),len(right))>=2)


def measure(hosts,name):
    rows=[]
    with release() as hd:
        for k,host in hosts:
            p=json.loads((PILOT/'config'/f'{k}.json').read_text())['planets'][0]
            data=hd[p['tag']].data
            mask=(data['FLAG']==0)&(abs(data['DT'])<p['window'])
            ep=data['EPOCH'][mask]; t=data['DT'][mask];s=data['FLUX_ERR'][mask]
            for epoch in np.unique(ep):
                ix=np.flatnonzero(ep==epoch);idx=ix[np.argsort(t[ix])]
                rows.append(dict(host=host,kic=k,cadence=p['cadence'],epoch=epoch,
                                 **event_metrics(t[idx],s[idx],p)))
    pd.DataFrame(rows).to_csv(OUT/f'{name}_events.csv',index=False)


def candidates():
    df=pd.read_csv(PREV/'selection.csv')
    legal=df[(df.status=='eligible unselected')&~df.selected&(df.n==1)&df.used_events.between(60,350)].copy()
    legal['duration_exposures']=[json.loads((PILOT/'config'/f'{k}.json').read_text())['planets'][0]['NEA_DURATION_HR']*3600/EXPOSURE[c]
                                for k,c in zip(legal.kic,legal.cadence)]
    lc=legal[legal.cadence=='LC'].sort_values(['duration_exposures','kic'])
    sc=legal[legal.cadence=='SC'].sort_values(['snr','kic'],ascending=[False,True])
    selected=[lc.iloc[0].kic,lc.iloc[-1].kic,sc.iloc[0].kic]
    assert len(set(selected))==3
    legal['chosen']=legal.kic.isin(selected)
    return legal


if __name__=='__main__':
    if sys.argv[1]=='dev':
        rows=pd.read_csv(PREV/'selection.csv')
        rows=rows[rows.host.isin(DEV)&rows.pilot]
        assert len(rows)==len(DEV)
        measure(zip(rows.kic,rows.host),'development')
    else:
        rows=candidates()
        rows.to_csv(OUT/'candidates.csv',index=False)
        chosen=rows[rows.chosen]
        measure(zip(chosen.kic,chosen.host),'fresh')

