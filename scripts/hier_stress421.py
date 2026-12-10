"""Post-freeze recovery on the original 421 fixed-shrinkage failure realizations."""
import json
from unittest.mock import patch
import numpy as np
import pandas as pd
import hier_recovery
from hier_events import OUT
import lc_recovery as old
from archive import ROOT
from stageb_windows import release
from lc_design import axis
from model import scaled_axis


def run():
    k=int(pd.read_csv(old.PREV/'selection.csv').query('host==421').kic.item())
    p=json.loads((old.PILOT/'config'/f'{k}.json').read_text())['planets'][0]
    with release() as hd:original=old.design(hd,p)
    q=pd.read_csv(ROOT/'data/metadata/quarterly_metadata.csv')
    q=q[(q.star_id==k)&(q.targettype.str.strip()=='long cadence')]
    quarters=[]
    for e,t,s,B in original:
        epoch=p['NEA_T0_BKJD']+e*p['NEA_PERIOD']
        quarters.append(q.loc[(q.start_time<=epoch)&(q.end_time>=epoch),'quarter'].item())
    if len(set(quarters))!=len(original):raise ValueError('requires one event per distinct quarter')
    center=3*np.log10(axis(p['NEA_PERIOD'],p['NEA_DURATION_HR']/24,.5,p['NEA_ROR'])/scaled_axis(0,p['NEA_PERIOD']))
    lo,hi=center-.22,center+.22
    truth,b,sd,ys=old.simulate(p,original,np.random.default_rng(20261208+421),lo,hi,128)
    events=[(e,0,t,s,B) for e,t,s,B in original]
    y=[np.concatenate(v) for v in zip(ys['M0'],ys['M1'])]
    formal=np.median(np.concatenate([e[2] for e in original]))
    # All quarters are singletons. Independent+quarter depth variance equals sd**2 exactly.
    # Retain both hyperprior atoms with the identical event-independent covariance.
    with patch.object(hier_recovery,'FRACTIONS',(0.,0.)):
        post=hier_recovery.infer(p,events,formal,lo,hi,y,241,32)
        ids=np.r_[0:8,128:136]
        fine=hier_recovery.infer(p,events,formal,lo,hi,[a[ids] for a in y],481,64)
    hist=pd.read_csv(old.OUT/'synthetic.csv').query('host==421')
    rows=[]
    for model,a in post.items():
        for j in range(len(a)):
            i=j%128;gen=['M0','M1'][j//128]
            h=hist[(hist.case==i)&(hist.generator==gen)&(hist.fitted=='M1')].iloc[0]
            np.testing.assert_allclose(10**truth[i],h.truth,rtol=1e-12)
            z=a[j];r=h.truth
            rows.append(dict(case=i,generator=gen,fitted=model,truth=r,rho16=z[1],rho50=z[2],rho84=z[3],
                rho025=z[0],rho975=z[4],inside68=z[1]<=r<=z[3],inside95=z[0]<=r<=z[4],
                historical_fixed_inside68=h.inside68))
    d=pd.DataFrame(rows);d.to_csv(OUT/'stress421_cases.csv',index=False);ans=[]
    for (gen,m),g in d.groupby(['generator','fitted']):
        diff=g.inside68.to_numpy(int)-g.historical_fixed_inside68.to_numpy(int)
        rng=np.random.default_rng(730421)
        boot=diff[rng.integers(len(g),size=(5000,len(g)))].mean(1)
        q=fine[m];delta=abs(post[m][ids,2]-q[:,2])/((q[:,3]-q[:,1])/2)
        ans.append(dict(generator=gen,fitted=m,n=len(g),coverage68=g.inside68.mean(),coverage95=g.inside95.mean(),
            fixed68=g.historical_fixed_inside68.mean(),paired_gain=diff.mean(),lo=np.quantile(boot,.025),
            hi=np.quantile(boot,.975),max_grid_shift=max(delta),width=(g.rho84-g.rho16).median()))
    pd.DataFrame(ans).to_csv(OUT/'stress421.csv',index=False)

if __name__=='__main__':run()

