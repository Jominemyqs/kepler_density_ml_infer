import json
import numpy as np
import pandas as pd
from scipy.stats import chi2
from koi97_ablate import diagnostics
from stageb_sampler import OUT
from stageb_assess import integration,take
from stageb_duration import Duration
from population_model import HostModel

def check(k):
    m=Duration(k);t=HostModel(k,'source',side='test');f=HostModel(k,'source',fine=True)
    p8=[];u8=[];records=[]
    for i in (0,1):
        path=OUT/'chains'/f'duration_{k}_{i}'
        with np.load(path.with_suffix('.npz')) as d: u8.append(d['x'])
        u,p,ph=take(path.with_suffix('.npz'),200);x=np.array([m.inverse(v)[0] for v in u]);p8.append(ph)
        info=json.loads(path.with_suffix('.json').read_text())
        w=np.array([f.logp(v)-m.base.logp(v) for v in x]);ef,s=integration(w,p[:,0])
        R=np.stack([t.residual(v)[0] for v in x]);off=0;tails=[]
        for _,_,y,_ in t.parts:
            n=len(y);tails.append(chi2.sf((R[:,off:off+n]**2).sum(1),n).mean());off+=n
        tails.append(chi2.sf((R*R).sum(1),off).mean())
        r=dict(kic=k,replicate=i,rhat=info['rhat'],ess=info['ess'],passed=info['passed'],first_tail=tails[0],
            second_tail=tails[1],joint_tail=tails[-1],quad_ess=ef,quad_shift=s,
            high_b_both=((ph[:,:,4]>.7)&(ph[:,:,9]>.7)).mean(),seconds=info['seconds'])
        for label,val in zip(['rho025','rho16','rho50','rho84','rho975'],np.quantile(ph[:,:,0],[.025,.16,.5,.84,.975])):r[label]=val
        records.append(r)
    n=min(v.shape[1] for v in p8)
    def combine(buf):return np.concatenate([v[:,np.linspace(0,v.shape[1]-1,n,dtype=int)] for v in buf])
    phy=combine(p8);u=combine(u8)
    # Monitor joint ridge occupancy in addition to smooth parameters and visited grazing.
    both=(phy[:,:,4]>.7)&(phy[:,:,9]>.7)
    z=np.concatenate([u,phy[:,:,[0,1,2,*range(4,14)]],both[:,:,None]],axis=2)
    rr,ee=diagnostics(z)
    for r in records:r.update(pooled_rhat=float(rr.max()),pooled_ess=float(ee.min()))
    return records
if __name__=='__main__':pd.DataFrame(check(11086270)+check(12252424)).to_csv(OUT/'duration_validation.csv',index=False)
