"""Project UKIRT source centroids onto DR25 masks and retain mask geometry for reuse."""
import io
import hashlib
from urllib.request import urlopen
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from koi850_evidence import OUT

def points():
    rows=[s.split() for s in (OUT/'ukirt.src').read_text().splitlines() if s.lstrip()[:1].isdigit()]
    return pd.DataFrame([[float(r[i]) for i in [0,1,4,6,7,9,10,11]] for r in rows],
        columns=['ra','dec','sep_arcsec','J','J_err','catalog_estimated_delta_Kp','star_prob','gal_prob'])

def project(item):
    d=points()
    with urlopen(item.url,timeout=45) as resp:raw=resp.read()
    assert hashlib.sha256(raw).hexdigest()==item.file_sha256
    with fits.open(io.BytesIO(raw)) as hd:
        mask=(hd[2].data.astype(int)&2)>0;w=WCS(hd[2].header).celestial
        x,y=w.all_world2pix(d.ra,d.dec,0);yy,xx=np.where(mask)
        d['min_dist_px']=np.hypot(x[:,None]-xx,y[:,None]-yy).min(1)
        d['inside']=np.any((np.floor(x[:,None]+.5)==xx)&(np.floor(y[:,None]+.5)==yy),axis=1)
        d['quarter']=item.quarter
    return d

if __name__=='__main__':
    q=pd.read_csv(OUT/'fits_quarters.csv')
    with ThreadPoolExecutor(max_workers=4) as pool:tables=list(pool.map(project,q.itertuples()))
    pd.concat(tables).to_csv(OUT/'ukirt_apertures.csv',index=False)
