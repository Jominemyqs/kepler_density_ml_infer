"""Check the independent leverage of each spectrograph before using transit flux."""
import numpy as np
import pandas as pd
from koi1_inputs import OUT
from koi1_orbit import RV
from koi98_scale import normalized,LEVELS

def run(output=OUT):
    # Nested-resolution deterministic quadrature; wide outer cells cover the weak orbital base.
    x=np.unique(np.r_[np.linspace(-.5,.5,101),np.linspace(-.075,.075,75)].round(9))
    widths=np.gradient(x)
    h,k=np.meshgrid(x,x,indexing='ij');rows=[]
    for instrument in ('HIRES','SOPHIE'):
        rv=RV(instrument=instrument)
        logl=np.array([[rv.loglike(a,b) for b in x] for a in x])
        logw=logl-(h*h+k*k)/.02+np.log(np.outer(widths,widths))
        w=normalized(logw)
        def quant(arr):return np.interp(LEVELS,np.cumsum(arr)-.5*arr,x)
        lo,l,mid,u,hi=quant(w.sum(0))
        qh=quant(w.sum(1))
        rows.append(dict(instrument=instrument,k025=lo,k16=l,k50=mid,k84=u,k975=hi,
                         h16=qh[1],h50=qh[2],h84=qh[3],p_k_le_minus087=w[k<=-.087].sum(),
                         boundary_mass=w[(np.maximum(abs(h),abs(k))>.45)].sum()))
    pd.DataFrame(rows).to_csv(output/'spectrograph_sensitivity.csv',index=False)
if __name__=='__main__':run()

