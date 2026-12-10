"""Resolve held-out discrepancies by empirical covariance eigenmode, at a common mean."""
import json
import numpy as np
import pandas as pd
from stellar_mcmc import Fit
from stellar_observations import TARGETS,OUT
from stellar_scoring import prediction

def audit():
    rows=[]
    for i in TARGETS:
        mode='blend_eclipse' if i in (1,98) else 'imaging_eclipse' if i in (5,97) else 'event_eclipse'
        m=Fit(i,mode,'test')
        info=json.loads((OUT/f'run_{i}_{mode}.json').read_text())[-1]
        x=np.load(OUT/f"{i}_{mode}_{info['draws']}.npz")['x'].reshape(-1,m.dim)
        mu=prediction(m,x[np.linspace(0,len(x)-1,256,dtype=int)]).mean(0)
        sd=np.sqrt(m.d['test_white'].diagonal())
        eig,V=np.linalg.eigh(m.cov/np.outer(sd,sd))
        coord=V.T@((m.y-mu)/sd)
        small=eig<.85
        rows.append(dict(koi=i,mode=mode,n_cal=sum(m.d['split']==0),n_bins=len(eig),below_085=sum(small),
                    min_eigenvalue=eig.min(),max_eigenvalue=eig.max(),Q_white=coord@coord,Q_empirical=sum(coord**2/eig),
                    small_modes_Q_white=sum(coord[small]**2),small_modes_Q_empirical=sum(coord[small]**2/eig[small]),
                    E_empirical_Q_if_white=sum(1/eig)))
    pd.DataFrame(rows).to_csv(OUT/'covariance_modes.csv',index=False)
if __name__=='__main__':audit()
