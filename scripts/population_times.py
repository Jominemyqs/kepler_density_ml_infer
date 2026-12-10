"""Independent audit of fit-block quadrature at actual exposure times and weights."""
import io
import json
from zipfile import ZipFile
import batman
import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.linalg import solve_triangular
from population_data import OUT,EXPOSURE,observed,archive
from population_model import HostModel
from koi97_models import Transit

def run():
    df=pd.read_csv(OUT/'model_diagnostics.csv')
    with ZipFile(archive()) as z:
        raw=z.read(next(n for n in z.namelist() if '67KOI_transit' in n))
    rows=[]
    with fits.open(io.BytesIO(raw)) as h:
        meta={r['KOI']:r for r in h['TARGETS'].data}
        for job in df[df['mode']=='source'].itertuples():
            m=HostModel(job.kic,'source');fine=HostModel(job.kic,'source',fine=True)
            with np.load(OUT/job.samples) as f:
                x=f['x'];sub=x[:,[x.shape[1]//3,2*x.shape[1]//3]].reshape(-1,m.dim)
            obs=[observed(h,p['tag'],meta[p['tag']])[1] for p in m.planets]
            duplicates=np.intersect1d(obs[0][0],obs[1][0]) if m.n==2 else []
            for i,(p,arr) in enumerate(zip(m.planets,obs)):
                t,dt,y,s,_,ep=arr
                with np.load(OUT/'observations'/(p['koi']+'.npz')) as d:
                    select=np.isin(ep,d['epoch'][d['split']==1])&~np.isin(t,duplicates)
                    bins=d['fit_bins'];edges=d['edges'];cov=d['fit_cov']
                    b=np.clip(np.searchsorted(edges,dt[select])-1,0,23);w=s[select]**-2
                    den=np.bincount(b,weights=w,minlength=24)[bins]
                    actual=1+np.bincount(b,weights=(y[select]-1)*w,minlength=24)[bins]/den
                    np.testing.assert_allclose(actual,d['fit_y'],rtol=0,atol=1e-13)
                t=np.ascontiguousarray(dt[select]);src=m.parts[i][0]
                full=Transit(src.row,t);full.density_bounds=(0,6)
                n=21 if p['cadence']=='SC' else 61
                full.model=batman.TransitModel(full.p,t,supersample_factor=n,exp_time=EXPOSURE[p['cadence']]/86400*(1-1/n))
                for draw,x in enumerate(sub):
                    u,physical,_=m.decode(x);signal=full.evaluate(m.names,u[i])-1
                    exact=1+physical[3]*np.bincount(b,weights=w*signal,minlength=24)[bins]/den
                    for label,model in [('6',m),('12',fine)]:
                        src,weights,y,inv=model.parts[i]
                        pred=1+physical[3]*((src.evaluate(model.names,u[i]).reshape(weights.shape)-1)*weights).sum(1)
                        diff=pred-exact
                        rows.append(dict(host=job.host,kic=job.kic,koi=p['koi'],draw=draw,nodes=label,
                            exposures=len(t),substeps_exact=n,max_abs_ppm=1e6*max(abs(diff)),
                            max_formal_bin_sd=max(abs(diff)/np.sqrt(np.diag(cov))),
                            delta_exact_loglike=.5*(np.sum((inv@(pred-y))**2)-np.sum((inv@(exact-y))**2))))
    pd.DataFrame(rows).to_csv(OUT/'actual_time_quadrature.csv',index=False)
if __name__=='__main__':run()
