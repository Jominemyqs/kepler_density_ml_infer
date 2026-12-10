"""Importance sensitivity for finite inclination and unreported ground-ephemeris covariance."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from model import scaled_axis
from koi1_inputs import OUT,P
from koi1_orbit import mean_anomaly,eclipse
from koi98_scale import normalized,quantiles

def timing(rho,b,h,k):
    e=np.hypot(h,k);omega=np.arctan2(k,h);ci=b*(1+k)/(scaled_axis(np.log10(rho),P)*(1-e*e))
    def sep(u):
        return (np.cos(u)**2+ci**2*np.sin(u)**2)/(1+e*np.cos(u-omega))**2
    def phase(u):
        return (mean_anomaly(u[1]-omega,e)-mean_anomaly(u[0]-omega,e))%(2*np.pi)/(2*np.pi)
    nominal=np.array([np.pi/2,3*np.pi/2])
    centers=[minimize_scalar(sep,bounds=(u-.25,u+.25),method='bounded',options={'xatol':1.e-12}).x for u in nominal]
    fine=phase(centers);old=phase(nominal)
    return (fine-.5)*P*1440+37/60,(fine-old)*P*86400
def run():
    rows=[]
    for label in ('O2','O4'):
        c=np.load(OUT/f'mh_{label}_all.npz')['physical'];p=c[:,::max(1,c.shape[1]//256)].reshape(-1,10)
        t,sec=np.array([timing(x[0],x[1],x[5],x[6]) for x in p]).T
        res=t[:,None]-[1.8,.7];cycles=np.array([148.5,45.5]);st=.00038*1440;sp=.000017*1440
        for corr in (-.9,0.,.9):
            cov=np.diag(np.square([3.6,3.1]))+st**2+sp**2*np.outer(cycles,cycles)+corr*st*sp*(cycles[:,None]+cycles)
            w=normalized(-.5*np.einsum('ni,ij,nj->n',res,np.linalg.inv(cov),res)-eclipse(p[:,5],p[:,6]))
            q=quantiles(p[:,0],w);old=quantiles(p[:,0],np.full(len(w),1/len(w)))
            rows.append(dict(scenario=label,clock_corr=corr,draws=len(w),ess_fraction=1/(len(w)*(w@w)),
                p95_abs_timing_change_seconds=np.quantile(abs(sec),.95),rho_median_shift=q[2]-old[2],
                delta_halfwidth=(q[3]-q[1]-old[3]+old[1])/2))
    pd.DataFrame(rows).to_csv(OUT/'clock_sensitivity.csv',index=False)
if __name__=='__main__':run()

