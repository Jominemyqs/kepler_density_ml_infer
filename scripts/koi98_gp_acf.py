"""Cadence-pair OOT diagnostics with actual time gaps and event-level pooling."""
import numpy as np
import pandas as pd
from koi98_gp import OUT,Target

LAGS=np.array([1,2,3,4,5,6,8,10,12,15,20,25,30,45,60])
def main():
    # Baselines fit to OOT only. No in-transit residual enters the ACF.
    m=Target('98_all').model;d=m.data; rows=[]
    for j in range(m.n):
        sel=(m.event==j)&(np.abs(d['DT'])>.75*m.fit.row['NEA_DURATION_HR']/24)
        t=d['DT'][sel]*86400/58.8488
        cadence=np.rint(t-t[0]).astype(int)
        assert len(set(cadence))==len(t) and np.max(abs(t-t[0]-cadence))<.25
        s=d['FLUX_ERR'][sel];y=m.y[sel];B=np.polynomial.polynomial.polyvander(m.u[sel],d['order'][j])/s[:,None]
        z=y/s-B@np.linalg.lstsq(B,y/s,rcond=None)[0]
        for lag in LAGS:
            a,b=np.intersect1d(cadence+lag,cadence,return_indices=True)[1:]
            if not len(a):continue
            rows.append(dict(epoch=d['epoch'][j],quarter=d['quarter'][j],lag=lag,pairs=len(a),prod=z[a]@z[b],
                             left=z[a]@z[a],right=z[b]@z[b],fluxcov_ppm2=(z[a]*s[a])@(z[b]*s[b])*1e12,
                             formal_ppm=np.median(s)*1e6,oot_sd=z.std(),acf=(z[a]@z[b])/np.sqrt((z[a]@z[a])*(z[b]@z[b]))))
    df=pd.DataFrame(rows);df.to_csv(OUT/'acf_events.csv',index=False)
    result=[]
    for keys,group in df.groupby(['quarter','lag']):
        result.append(dict(quarter=keys[0],lag=keys[1],events=len(group),acf=group['prod'].sum()/np.sqrt(group.left.sum()*group.right.sum()),
                           median_event=group.acf.median(),event16=group.acf.quantile(.16),event84=group.acf.quantile(.84),
                           cov_ppm2=group.fluxcov_ppm2.sum()/group.pairs.sum()))
    pd.DataFrame(result).to_csv(OUT/'acf_quarters.csv',index=False)
if __name__=='__main__':main()

