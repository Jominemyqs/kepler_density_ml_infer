"""Repeated Gaussian outcomes at the development stars' fixed observed designs."""
import numpy as np
import pandas as pd
from scipy.stats import norm
from prospective_fit import OLD,OUT
from prospective_predict import Prediction
from stageb_windows import EventTarget

def run():
    rng=np.random.default_rng(195830)
    rows=[]
    for k,host in [(5780885,97),(10264660,98)]:
        t=EventTarget(k,'full','test');w=t.win;p=Prediction(t)
        with np.load(OLD/'chains'/f'A_{k}_full.npz') as f:x=f['x'][0,100]
        delta,B,sd=p.fields(x);assert np.max(abs(delta[p.oot]))<1e-10
        for i,ep in enumerate(w.data['epoch']):
            inside=(w.event==i)&p.inner;outside=(w.event==i)&p.oot
            if not inside.any():continue
            s=w.data['FLUX_ERR'];v=s[inside]**-2;v/=sum(v)
            b=v@B[inside];depth=sd*(v@delta[inside])
            var=(v*s[inside])@(v*s[inside])+depth**2
            reps=1024
            beta=rng.normal(size=(4,reps))
            # Equivalent sufficient observation of weighted inner mean. Independent formal
            # noise and random event depth can be combined for this one projection.
            inn=b@beta+rng.normal(size=reps)*np.sqrt(var)
            X=B[outside];y=X@beta+rng.normal(size=(len(X),reps))*s[outside,None]
            beta_mean=p.cov[i]@(X.T@(y/s[outside,None]**2))
            for task,mu,variance in [('unconditional',0.,var+b@b),
                ('conditional',b@beta_mean,var+b@p.cov[i]@b),('plug_in',b@beta_mean,var)]:
                z=(inn-mu)/np.sqrt(variance)
                row=dict(host=host,epoch=ep,task=task,reps=reps,sigma_ppm=np.sqrt(variance)*1e6)
                for level in (.68,.95):
                    row['coverage'+str(round(level*100))]=np.mean(abs(z)<=norm.ppf((1+level)/2))
                rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/'simulation_check.csv',index=False)
if __name__=='__main__':run()

