"""Unbinned whole-event marginal likelihood, retaining each selected polynomial order."""
import ctypes
import hashlib
import io
import json
from zipfile import ZipFile

import numpy as np
import pandas as pd
from astropy.io import fits
from numpy.ctypeslib import ndpointer
from archive import ROOT
from stellar_observations import archive
from stellar_mcmc import Fit
from koi97_models import Transit

OUT = ROOT/'results/koi98_full_window'
OUT.mkdir(exist_ok=True)
BLOCKS = ((3,4,5,6),(7,8,9),(10,11,12,13))
LEVELS = [.025,.16,.5,.84,.975]

def prepare():
    record=json.loads((ROOT/'data/catalog/release67/release.json').read_text())
    with ZipFile(archive()) as z:
        member=next(n for n in z.namelist() if '4KOI_asteroseismic' in n)
        content=z.read(member)
    sha=hashlib.sha256(content).hexdigest()
    assert sha==record['members'][member]
    quarters=pd.read_csv(ROOT/'data/metadata/quarterly_metadata.csv')
    design=[]
    with fits.open(io.BytesIO(content)) as h:
        for i in (97,98):
            tag=f'KOI-{i}.01'
            r=h['TARGETS'].data
            r=r[r['KOI']==tag][0]
            segments=h['SEGMENTS'].data
            segments=segments[(segments['KOI']==tag)&segments['USED']]
            d=h[tag].data
            ok=d['FLAG']==0
            epoch,index=np.unique(d['EPOCH'][ok],return_inverse=True)
            assert list(segments['EPOCH'])==list(epoch) and r['USE_CADENCE']=='SC'
            qrows=quarters[(quarters.star_id==r['KIC'])&(quarters.targettype.str.strip()=='long cadence')]
            q=[qrows.loc[(qrows.start_time<=t)&(qrows.end_time>=t),'quarter'].item() for t in segments['TC_PRED']]
            if i==98: assert set(q)==set(sum(BLOCKS,()))
            data={k:np.asarray(d[k][ok],float) for k in ('DT','FLUX','FLUX_ERR')}
            assert np.all(data['FLUX_ERR']>0) and all(np.isfinite(v).all() for v in data.values())
            np.savez_compressed(OUT/f'data_{i}.npz',**data,event=index,epoch=epoch,quarter=q,
                                order=segments['POLY_ORDER'].astype(int),width=r['T_OOT'],in_transit=d['IN_TRANSIT'][ok])
            for j,e in enumerate(epoch):
                design.append(dict(koi=i,epoch=e,quarter=q[j],order=segments['POLY_ORDER'][j],
                                   n=sum(index==j),block=next((k for k,b in enumerate(BLOCKS,1) if q[j] in b),0)))
    pd.DataFrame(design).to_csv(OUT/'events.csv',index=False)
    (OUT/'design.json').write_text(json.dumps(dict(member=member,sha256=sha,holdout_quarters=BLOCKS,
        primary='all events, measured dilution, random event depth and multiplicative polynomial baseline',
        comparisons=['three disjoint contiguous quarter blocks, each predicted from the other two',
                     'no dilution','same 82 fit epochs as the folded study','fixed zero depth scatter'],
        gate='max split rank/folded Rhat <= 1.01, min integrated ESS >= 400',
        stability='report median displacement and 68% half-width ratio; descriptive flag if >0.5 folded half-width or ratio outside [0.8,1.25]',
        conditioning='upstream masks, normalization, orders and event selection fixed'),indent=2))

class Window:
    def __init__(self,i,blend=True,step=18,legacy_grid=False,data_path=None,fit=None):
        self.fit=Fit(i,'blend_eclipse' if blend else 'event_eclipse') if fit is None else fit
        with np.load(OUT/f'data_{i}.npz' if data_path is None else data_path) as f:self.data={k:f[k] for k in f}
        d=self.data; self.event=np.ascontiguousarray(d['event'],dtype=np.int32)
        self.n=len(d['epoch']);self.w=np.ascontiguousarray(d['FLUX_ERR']**-2)
        self.y=np.ascontiguousarray(d['FLUX']-1)
        self.u=np.ascontiguousarray(d['DT']/d['width'])
        if legacy_grid:
            self.t=np.linspace(-.17,.17,4897)
        else:
            half=int(np.ceil(float(d['width'])*86400/step))+1
            self.t=np.arange(-half,half+1)*step/86400
        pos=np.clip((d['DT']-self.t[0])/(self.t[1]-self.t[0]),0,len(self.t)-1)
        self.index=np.minimum(pos.astype(np.int32),len(self.t)-2)
        self.alpha=np.ascontiguousarray(pos-self.index)
        self.transit=Transit(self.fit.row,self.t);self.transit.density_bounds=(0,6)
        self.base=np.zeros((self.n,18))
        def total(a):return np.bincount(self.event,weights=a,minlength=self.n)
        for j in range(7): self.base[:,j]=total(self.w*self.u**j)
        for j in range(4): self.base[:,7+j]=total(self.w*self.y*self.u**j)
        self.base[:,15]=total(self.w*self.y**2)
        self.norm=total(np.log(2*np.pi*d['FLUX_ERR']**2))
        self.active=np.arange(4)[None,:]<=d['order'][:,None]
        self.product=np.arange(4)[:,None]+np.arange(4)
        self.lib=ctypes.CDLL(str(OUT/'window_stats.so'))
        self.update=self.lib.window_update
        ip=ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
        dp=ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
        self.update.argtypes=[ctypes.c_int,ip,ip,dp,dp,dp,dp,dp,dp]
        self.update.restype=None
    def grid(self,v,fraction):
        return np.ascontiguousarray(fraction*(self.transit.evaluate(self.fit.names,v)-1))
    def terms(self,grid,baseline_sd=.05):
        sums=self.base.copy()
        self.update(len(self.event),self.event,self.index,self.alpha,self.u,self.w,self.y,grid,sums)
        gram=baseline_sd**2*sums[:,self.product]*self.active[:,:,None]*self.active[:,None,:]+np.eye(4)
        rhs=baseline_sd*sums[:,7:11]*self.active
        cross=baseline_sd*sums[:,11:15]*self.active
        sol=np.linalg.solve(gram,np.stack([rhs,cross],axis=-1))
        base=sums[:,15]-(rhs*sol[:,:,0]).sum(1)+np.linalg.slogdet(gram)[1]
        depth_rhs=sums[:,16]-(cross*sol[:,:,0]).sum(1)
        depth_precision=sums[:,17]-(cross*sol[:,:,1]).sum(1)
        return base,depth_rhs,depth_precision
    @staticmethod
    def likelihood(terms,sd):
        base,a,g=terms
        scale=1+sd**2*g
        return -.5*(base+np.log(scale)-sd**2*a*a/scale)

if __name__=='__main__':prepare()
