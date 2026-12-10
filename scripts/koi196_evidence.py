"""Checks of orbital evidence before using primary-transit flux."""
import numpy as np
import pandas as pd
from scipy.interpolate import RectBivariateSpline
from scipy.special import logsumexp
from koi196_orbit import OUT, P,T0, Factors, velocity, phase_shift

def grid_summary(h,k,logw):
    w=np.exp(logw-logsumexp(logw))
    result={}
    for key,axis,weight in [('h',h,w.sum(1)),('k',k,w.sum(0))]:
        for name,val in zip(['025','16','50','84','975'], np.interp([.025,.16,.5,.84,.975],np.cumsum(weight)-weight/2,axis)):
            result[key+name]=val
    result.update(p_k_negative=w[:,k<0].sum()+.5*w[:,k==0].sum(),
                  p_k_le_clm=w[:,k<=-.217].sum(),grid_edge_mass=w[(abs(h[:,None])>.625)|(abs(k[None,:])>.625)].sum())
    return result

def run():
    h=np.linspace(-.65,.65,651);k=np.linspace(-.65,.65,327)
    H,K=np.meshgrid(h,k,indexing='ij')
    timing=np.load(OUT/'timing.npz');ph=phase_shift(H,K)
    published=-.5*((ph+.001)/np.where(ph+.001>=0,.004,.011))**2
    occ=np.interp(ph,timing['phase'],timing['both_2'],left=0,right=0)
    spline=Factors('O3').spline
    rv=spline(h,k);rows=[]
    for scale in [.05,.1,.2]:
        base=-(H**2+K**2)/(2*scale**2)
        for key,factor in [('weak',0),('timing',occ),('SOPHIE',rv),('both',rv+occ),('published_timing',published),('published_both',rv+published)]:
            factor=np.broadcast_to(factor,H.shape)
            logbf=logsumexp(base+factor)-logsumexp(base)-factor[len(h)//2,len(k)//2]
            rows.append(dict(evidence=key,scale=scale,log_evidence_free_over_circular=logbf,**grid_summary(h,k,base+factor)))
    pd.DataFrame(rows).to_csv(OUT/'external_orbit_only.csv',index=False)
    rows=[]
    for key in ('both_1','both_2','q1_2','q2_2'):
        curve=timing[key]
        l=np.interp(ph,timing['phase'],curve,left=0,right=0)
        rows.append(dict(timing=key,peak_phase=.5+timing['phase'][curve.argmax()],peak_lnL_vs_no_eclipse=curve.max(),
                         **grid_summary(h,k,-(H**2+K**2)/.02+l)))
    pd.DataFrame(rows).to_csv(OUT/'timing_checks.csv',index=False)
    # Drop each velocity in turn. Coarse RV grids interpolated before combining with the narrow clock.
    frame=pd.read_csv(OUT/'rv_design.csv')
    coarse=np.linspace(-.65,.65,37);rows=[]
    for idx in [-2,-1,*frame.index]:
        group=frame.drop(idx) if idx>=0 else frame.copy()
        if idx==-2:
            # Separate the two velocity campaigns across their 84-day gap.
            group['instrument']=np.where(group.bjd_minus2454900<800,'early','late')
        r=velocity(group)
        z=np.array([[r.loglike(x,y,2454833+T0) for y in coarse] for x in coarse])
        sp=RectBivariateSpline(coarse,coarse,z)
        ll=sp(h,k)
        rows.append(dict(drop=idx,profile_delta_k_clm_vs_zero=sp(h,[-.217]).max()-sp(h,[0.]).max(),
                 **grid_summary(h,k,-(H**2+K**2)/.02+ll+published)))
    pd.DataFrame(rows).to_csv(OUT/'rv_influence.csv',index=False)
    r=velocity();fine=velocity(nodes=48);rng=np.random.default_rng(1962026)
    row=[]
    for x,y in rng.uniform(-.45,.45,(90,2)):
        ref=r.loglike(x,y,2454833+T0)
        row.append((x,y,spline.ev(x,y)-ref,ref-fine.loglike(x,y,2454833+T0),r.loglike(x,y,2454833+T0+120/86400)-ref))
    pd.DataFrame(row,columns=['h','k','interp_error','quadrature_error','clock120_delta']).to_csv(OUT/'rv_accuracy.csv',index=False)
if __name__=='__main__':run()

