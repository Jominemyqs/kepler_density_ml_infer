"""Recover the marginalized SOPHIE nuisance posterior and plot the measured velocities."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import log_ndtr,logsumexp
from koi196_orbit import OUT,P,T0
from koi1_orbit import rv_shape

def run():
    frame=pd.read_csv(OUT/'rv_design.csv').query('use')
    y=frame.rv.values;error=frame.error.values;t=frame.bjd.values;clock=2454833+T0
    nodes,weights=np.polynomial.legendre.leggauss(24)
    jitter=.3*(60/.3)**((nodes+1)/2)
    variance=error**2+jitter[:,None]**2
    inv=1/variance
    prior_precision=np.diag(1/np.square([1000.,50.,250.]))
    phase=np.linspace(0,1,201);rng=np.random.default_rng(614196)
    curves=[];records=[]
    p=np.load(OUT/'mh_O4pub_all.npz')['physical'].reshape(-1,10)
    for draw in p[rng.choice(len(p),1500,replace=False)]:
        h,k=draw[5:7]
        X=np.column_stack([np.ones(len(t)),(t-2455000)/365.25,rv_shape(t,h,k,clock,P)])
        prec=prior_precision+np.einsum('ni,jn,nk->jik',X,inv,X)
        cov=np.linalg.inv(prec)
        rhs=(inv*y)@X
        means=np.einsum('nij,nj->ni',cov,rhs)
        kernel=-.5*((inv*y**2).sum(1)-(means*rhs).sum(1)+np.log(variance).sum(1)+np.linalg.slogdet(prec)[1])
        logw=kernel+log_ndtr(means[:,2]/np.sqrt(cov[:,2,2]))+np.log(weights)
        j=rng.choice(len(jitter),p=np.exp(logw-logsumexp(logw)))
        while True:
            coeff=rng.multivariate_normal(means[j],cov[j])
            if coeff[2]>0:break
        gamma,drift,K=coeff
        curve=gamma+drift*(np.mean(t)-2455000)/365.25+K*rv_shape(clock+phase*P,h,k,clock,P)
        curves.append(curve)
        z=(y-X@coeff)/np.sqrt(variance[j]);rep=rng.normal(size=len(t))
        records.append([gamma,drift,K,jitter[j],np.max(abs(z)),np.max(abs(rep))])
    a=pd.DataFrame(records,columns=['gamma_m_s','drift_m_s_yr','K_m_s','jitter_m_s','obs_max_abs_z','rep_max_abs_z'])
    a.to_csv(OUT/'velocity_conditional_draws.csv',index=False)
    fig,ax=plt.subplots(figsize=(7,3.5),layout='constrained')
    lo,med,hi=np.quantile(curves,[.025,.5,.975],axis=0)
    ax.fill_between(phase,lo,hi,alpha=.24,label='95% orbital velocity at mean date')
    ax.plot(phase,med)
    rv=y-(t-np.mean(t))/365.25*a.drift_m_s_yr.median()
    ax.errorbar(((t-clock)/P)%1,rv,yerr=error,fmt='o',color='.15',label='SOPHIE, formal errors')
    ax.set(xlabel='Orbital phase from primary transit',ylabel='RV relative to −27 km/s (m/s)')
    ax.legend(fontsize=9);fig.savefig(OUT/'sophie_velocities.png',dpi=170);plt.close(fig)
if __name__=='__main__':run()

