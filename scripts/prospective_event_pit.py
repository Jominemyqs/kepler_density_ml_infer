"""Supplementary event-mean predictive interval coverage. No role in frozen gates."""
import numpy as np
import pandas as pd
from scipy.special import ndtr
from prospective_fit import OUT,paths
from stageb_windows import EventTarget
from stageb_assess import take
from prospective_predict import Prediction,bin_sum

def run():
    rows=[]
    for r in pd.read_csv(OUT/'host_models.csv').itertuples():
        if r.status!='evaluated':continue
        with paths():t=EventTarget(r.kic,'full',side='test',mode=r.mode)
        p=Prediction(t);w=t.win;inside=p.inner;e=w.event[inside]
        if not len(e):continue
        sig=w.data['FLUX_ERR'][inside]
        den=bin_sum(e,sig**-2,w.n);active=den>0
        weights=sig**-2/den[e]
        def avg(v):return bin_sum(e,weights*v,w.n)[active]
        y=avg(w.y[inside])
        epochs=w.data['epoch'][active]
        x,_,_=take(OUT/'chains'/(r.chain+'.npz'),64)
        cdf={task:[] for task in ('unconditional','conditional','plug_in')}
        for draw in x:
            f,B,sd=p.fields(draw);fbar=avg(f[inside])
            b=np.stack([avg(col) for col in B[inside].T],axis=1)
            mu=fbar+(b*p.beta[active]).sum(1)
            var=1/den[active]+(sd*fbar)**2
            base=np.einsum('ei,eij,ej->e',b,p.cov[active],b)
            for task,m,s2 in [('unconditional',fbar,var+(b*b).sum(1)),
                    ('conditional',mu,var+base),('plug_in',mu,var)]:
                cdf[task].append(ndtr((y-m)/np.sqrt(s2)))
        for task,values in cdf.items():
            for ep,F in zip(epochs,np.mean(values,axis=0)):
                rows.append(dict(host=r.host,mode=r.mode,epoch=int(ep),task=task,pit=F,
                    inside68=.16<=F<=.84,inside95=.025<=F<=.975,computational=r.computational,
                    support_ok=r.support_ok))
    pd.DataFrame(rows).to_csv(OUT/'event_interval_coverage.csv',index=False)
if __name__=='__main__':run()

