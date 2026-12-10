import json
import numpy as np
import pandas as pd
from koi97_ablate import diagnostics
from stageb_sampler import OUT,PILOT

def run():
    rows=[];branches=[]
    for k in (11086270,12252424):
        for path in [PILOT/'refined'/f'{k}_source',OUT/'chains'/f'multi_{k}',OUT/'chains'/f'multi_{k}_rep']:
            with np.load(path.with_suffix('.npz')) as f:x,p=f['x'],f['physical']
            names=['rho','q1','q2','f']+[f'{v}_{i}' for i in (1,2) for v in ('b','r','h','k','t0')]
            for j,name in enumerate(names):
                z=p[:,:,j]
                if np.ptp(z)<1e-14:continue
                R,E=diagnostics(z[:,:,None]);q=np.quantile(z,[.16,.5,.84])
                rows.append(dict(kic=k,run=path.name,parameter=name,rhat=R[0],ess=E[0],q16=q[0],q50=q[1],q84=q[2]))
            # Continuous geometry ridges are possible even when no draws graze.
            flags=[p[:,:,4]>.7,p[:,:,9]>.7]
            for i in range(4):
                mask=(flags[0]==bool(i&1))&(flags[1]==bool(i&2))
                branches.append(dict(kic=k,run=path.name,high_b_1=bool(i&1),high_b_2=bool(i&2),
                    probability=mask.mean(),min_chain=mask.mean(1).min(),max_chain=mask.mean(1).max(),
                    transitions=int((np.diff(mask.astype(int),axis=1)!=0).sum())))
    pd.DataFrame(rows).to_csv(OUT/'multi_parameters.csv',index=False);pd.DataFrame(branches).to_csv(OUT/'multi_geometry.csv',index=False)
if __name__=='__main__':run()
