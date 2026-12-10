"""Disjoint late-mission secondary-only search with orbit-level null calibration."""
import io
import json
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen
import hashlib
import numpy as np
import pandas as pd
from astropy.io import fits
from koi850_fit import OUT,SOURCE
from koi850_evidence import OUT as META


def extract(row):
    # Only retain the phase range needed for masked local secondary windows.
    with urlopen(row.url,timeout=45) as response:raw=response.read()
    assert hashlib.sha256(raw).hexdigest()==row.file_sha256
    with fits.open(io.BytesIO(raw)) as hd:
        data=hd[1].data
        t,y,s=(np.asarray(data[k],dtype=float) for k in ('TIME','SAP_FLUX','SAP_FLUX_ERR'))
        mask=(data['SAP_QUALITY']==0)&np.isfinite(t+y+s)&(s>0)
        return np.stack([t[mask],y[mask],s[mask],np.full(mask.sum(),row.quarter)],axis=1)


def template(dt,T):
    tt=dt[:,None]+29.4244/1440*((np.arange(31)+.5)/31-.5)
    return np.clip((T/2-np.abs(tt))/(.15*T),0,1).mean(1)


def projection(t,y,s,T):
    within=abs(t)<2*T;t=t[within];y=y[within];s=s[within]
    d=template(t,T)
    if sum((d==0)&(t<0))<2 or sum((d==0)&(t>0))<2 or sum(d>0)<2:return 0.,0.
    scale=np.median(y[d==0]);r=y/scale-1;w=scale/s
    X=np.column_stack([np.ones(len(t)),t/T])*w[:,None]
    z=-d*w
    z-=X@np.linalg.lstsq(X,z,rcond=None)[0]
    return z@(w*r),z@z


def measure(A,G):
    a=A.sum(0);g=G.sum(0);depth=a/g
    n=(G>0).sum(0)
    se=np.sqrt(n/(n-1)*((A-G*depth)**2).sum(0))/g
    return depth,se,n


def run():
    cfg=json.loads((SOURCE/'config/6291653.json').read_text())['planets'][0]
    P,T,T0=cfg['NEA_PERIOD'],cfg['NEA_DURATION_HR']/24,cfg['NEA_T0_BKJD']
    path=META/'secondary_points.npz'
    if not path.exists():
        rows=pd.read_csv(META/'fits_quarters.csv').query('quarter>=13')
        with ThreadPoolExecutor(max_workers=4) as pool:data=np.vstack(list(pool.map(extract,rows.itertuples())))
        ph=((data[:,0]-T0)/P)%1;np.savez_compressed(path,data=data[(ph>.4-2*T/P)&(ph<.6+2*T/P)])
    t,y,s,q=np.load(path)['data'].T
    ep=np.floor((t-T0)/P).astype(int);phase=np.linspace(.4,.6,81);events=[]
    for epoch in np.unique(ep):
        mask=ep==epoch
        quarters=np.unique(q[mask]); # assign one chronological group per orbit
        if len(quarters)>1:continue
        pairs=[projection(t[mask]-(T0+P*(epoch+f)),y[mask],s[mask],T) for f in phase]
        events.append((epoch,quarters[0],np.array(pairs)))
    mat=np.stack([e[2] for e in events]);q=np.array([e[1] for e in events])
    info={};table=[];rng=np.random.default_rng(701850)
    for name,mask in [('search',q<=15),('repeat',q>=16),('all',q>0)]:
        A,G=mat[mask,:,0],mat[mask,:,1]
        d,se,n=measure(A,G)
        # Self-normalized sum invariant in its denominator under whole-event sign flips.
        norm=np.sqrt((A*A).sum(0));z=A.sum(0)/norm
        for j,f in enumerate(phase):table.append(dict(block=name,phase=f,n=n[j],depth_ppm=d[j]*1e6,se_ppm=se[j]*1e6,score=z[j]))
        if name=='search':
            peak=np.argmax(z)
            sims=rng.choice([-1,1],size=(4096,len(A)))@A/norm
            info['p_search_max']=(1+np.sum(sims.max(1)>=z[peak]))/4097
        info[name]=dict(n_at_peak=int(n[peak]),phase=float(phase[peak]),depth_ppm=d[peak]*1e6,se_ppm=se[peak]*1e6,
            at_half_depth_ppm=d[40]*1e6,at_half_se_ppm=se[40]*1e6)
    info['timing_candidate']=bool(info['p_search_max']<.01 and 0<peak<80 and info['repeat']['depth_ppm']>=3*info['repeat']['se_ppm'])
    pd.DataFrame(table).to_csv(OUT/'secondary.csv',index=False)
    (OUT/'secondary.json').write_text(json.dumps(info,indent=2))

if __name__=='__main__':run()
