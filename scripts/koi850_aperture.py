"""Verify DR25 headers and project Gaia catalogue positions onto each optimal mask."""
import io
import hashlib
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
from archive import ROOT
from koi850_evidence import OUT

def fetch(row):
    mirror='https://stpubdata.s3.amazonaws.com/kepler/public/lightcurves/0062/006291653/'+row.filename
    for url in (row.url,mirror):
        try:
            with urlopen(url,timeout=30) as response:raw=response.read()
            with fits.open(io.BytesIO(raw)) as hd:
                prim,lc,ap=(hdu.header for hdu in hd[:3])
                assert prim['KEPLERID']==6291653 and prim['DATA_REL']==25
                mask=(hd[2].data.astype(int)&2)>0
                w=WCS(ap).celestial
                if w.pixel_n_dim!=2:raise ValueError('missing aperture sky WCS')
                gaia=pd.read_csv(OUT/'gaia_cone.csv',dtype={'source_id':str})
                x,y=w.all_world2pix(gaia.ra,gaia.dec,0)
                yy,xx=np.where(mask)
                dist=np.sqrt((x[:,None]-xx)**2+(y[:,None]-yy)**2).min(1)
                gaia['quarter']=prim['QUARTER'];gaia['x_pixel']=x;gaia['y_pixel']=y
                gaia['nearest_optimal_pixel_center_px']=dist
                inside=[]
                for xx0,yy0 in zip(x,y):
                    i,j=np.floor(np.array([xx0,yy0])+.5).astype(int)
                    inside.append(bool(0<=j<mask.shape[0] and 0<=i<mask.shape[1] and mask[j,i]))
                gaia['centroid_in_optimal_pixel']=inside
                return dict(quarter=prim['QUARTER'],kic=prim['KEPLERID'],release=prim['DATA_REL'],url=url,
                    file_sha256=hashlib.sha256(raw).hexdigest(),date=datetime.now(timezone.utc).isoformat(),crowdsap=lc['CROWDSAP'],
                    flfrcsap=lc['FLFRCSAP'],mask_pixels=int(mask.sum()),mask_rows=mask.shape[0],mask_cols=mask.shape[1]),gaia
        except Exception as e:last_error=e
    raise RuntimeError(f'{row.filename}: {last_error}')

def main():
    files=pd.read_csv(ROOT/'data/metadata/mast_products.csv')
    rows=files[(files.kic==6291653)&(files.cadence=='LC')]
    with ThreadPoolExecutor(max_workers=4) as pool:out=list(pool.map(fetch,rows.itertuples()))
    q=pd.DataFrame([v[0] for v in out]).sort_values('quarter')
    assert q.quarter.tolist()==list(range(1,18))
    q.to_csv(OUT/'fits_quarters.csv',index=False)
    g=pd.concat([v[1] for v in out]);g.to_csv(OUT/'gaia_apertures.csv',index=False)
    one=g[g.quarter==1].copy()
    target=one[one.source_id=='2077424210192781440'].iloc[0]
    one['separation_arcsec']=SkyCoord(one.ra,one.dec,unit='deg').separation(SkyCoord(target.ra,target.dec,unit='deg')).arcsec
    one['delta_G']=one.phot_g_mean_mag-target.phot_g_mean_mag
    one[['source_id','separation_arcsec','delta_G','parallax','parallax_error']].sort_values('separation_arcsec').to_csv(OUT/'neighbors.csv',index=False)
if __name__=='__main__':main()
