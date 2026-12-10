"""Direct constrained searches for full and grazing geometries in the two warned systems."""
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import ndtr,ndtri
from stellar_mcmc import Fit,OUT
from model import scaled_axis

def search(i,mode):
    m=Fit(i,mode)
    def convert(x,grazing):
        a=x.copy();r=np.exp(x[2]);u=ndtr(x[1])
        b=(1-r+2*r*u) if grazing else (1-r)*u
        a[1]=ndtri(np.clip(b/(1+r),1e-14,1-1e-14))
        return a
    results=[]
    for branch in [False,True]:
        best=np.inf; params=None
        for rr in [m.row['NEA_ROR'],.15,.4,.7,.95]:
            for frac in [.05,.55,.93]:
                start=np.zeros(m.dim);start[1:3]=[ndtri(frac),np.log(rr)]
                start[0]=3*np.log10(m.row['NEA_PERIOD']/(np.pi*m.d['duration'])/scaled_axis(0,m.row['NEA_PERIOD']))
                def resid(x):
                    try:mu,_,_=m.evaluate(convert(x,branch))
                    except ValueError:return np.full(len(m.y)+m.dim-6,1e5)
                    # Gaussian eclipse components and any photometric contamination constraint.
                    return np.r_[m.inv@(mu-m.y),x[6:]]
                v=least_squares(resid,start,x_scale='jac',max_nfev=350)
                val=v.fun@v.fun
                if val<best:
                    try:_,physical,_=m.evaluate(convert(v.x,branch))
                    except ValueError:continue
                    best=val; params=physical
        if params is None:raise ValueError(f'no valid optimized geometry for KOI {i}, grazing={branch}')
        results.append(dict(koi=i,mode=mode,branch='grazing' if branch else 'full',
                            penalized_Q=best,rho=params[0],b=params[1],r=params[2]))
    return results

if __name__=='__main__':
    rows=[]
    for i,mode in [(1,'blend_eclipse'),(5,'event_eclipse'),(5,'imaging_eclipse')]:rows.extend(search(i,mode))
    pd.DataFrame(rows).to_csv(OUT/'geometry_profiles.csv',index=False)
