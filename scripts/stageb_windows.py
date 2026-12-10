"""Common release rows, forward model and exact Gaussian pushforward for paired likelihoods."""
import hashlib
import io
import json
from types import SimpleNamespace
from zipfile import ZipFile
import batman
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.sparse import csr_matrix
from astropy.io import fits
from population_data import OUT as PILOT,EXPOSURE,archive
from population_model import HostModel
from koi98_window import Window
from stageb_sampler import OUT

def release():
    with ZipFile(archive()) as z:
        buf=z.read(next(n for n in z.namelist() if '67KOI_transit' in n))
    if hashlib.sha256(buf).hexdigest()!='4f6ce80cf34b0dabc05ec0cabc587e2e90760421dfbe7bd3b41b348fa3bd294e':raise ValueError('release hash')
    return fits.open(io.BytesIO(buf))

def save_window(h,p,design,side):
    d=h[p['tag']].data; epochs=design['epoch'][design['split']==(1 if side=='fit' else 2)]
    edges=design['edges'];bins=np.clip(np.searchsorted(edges,d['DT'])-1,0,len(edges)-2)
    ok=(d['FLAG']==0)&np.isin(d['EPOCH'],epochs)&(abs(d['DT'])<p['window'])&np.isin(bins,design[side+'_bins'])
    s=h['SEGMENTS'].data
    orders={r['EPOCH']:int(r['POLY_ORDER']) for r in s[(s['KOI']==p['tag']) & s['USED']]}
    ep,ix=np.unique(d['EPOCH'][ok],return_inverse=True)
    assert np.array_equal(ep,epochs)
    data={k:np.array(d[k][ok],float) for k in ('DT','FLUX','FLUX_ERR','TREND','FLUX_DET','FLUX_DET_ERR')}
    data.update(event=ix,epoch=ep,order=[orders[k] for k in ep],width=p['release_width'],
        bin=np.searchsorted(design[side+'_bins'],bins[ok]),fold_y=design[side+'_y'],row_index=np.flatnonzero(ok))
    w=data['FLUX_DET_ERR']**-2;b=data['bin']
    np.testing.assert_allclose(np.bincount(b,weights=w*data['FLUX_DET'])/np.bincount(b,weights=w),data['fold_y'],rtol=0,atol=2e-13)
    path=OUT/'observations'/f"{p['koi']}_{side}.npz"
    np.savez_compressed(path,**data)

class Compressed:
    """Propagate mean, formal variances and each event's Gaussian random effects."""
    def __init__(self,win):
        d=win.data;b=d['bin'];w=d['FLUX_DET_ERR']**-2
        self.y=d['fold_y'];self.diag=1/np.bincount(b,weights=w)
        l=w*self.diag[b]/d['TREND']
        self.nb=len(self.diag);self.ne=win.n
        rows=b*self.ne+win.event
        active=win.active[win.event]
        self.operators=[]
        for j in range(4):
            a=l*win.u**j*active[:,j]
            R=csr_matrix((np.r_[a*(1-win.alpha),a*win.alpha],
                   (np.tile(rows,2),np.r_[win.index,win.index+1])),shape=(self.nb*self.ne,len(win.t)))
            self.operators.append(R)
        self.base=[np.asarray(op.sum(axis=1)).reshape(self.nb,self.ne) for op in self.operators]

    def moments(self,g,sd):
        term=[(op@g).reshape(self.nb,self.ne) for op in self.operators]
        mean=(self.base[0]+term[0]).sum(1)
        U=np.concatenate([.05*(a+t) for a,t in zip(self.base,term)]+[sd*term[0]],axis=1)
        return mean,np.diag(self.diag)+U@U.T

    def values(self,g,sd):
        mu,C=self.moments(g,sd);r=self.y-mu
        L=cho_factor(C,lower=True);Q=r@cho_solve(L,r)
        return -.5*(Q+2*np.log(L[0].diagonal()).sum()+self.nb*np.log(2*np.pi)),Q,self.nb

class EventTarget:
    def __init__(self,kic,rep,side='fit',mode='source',fine=False):
        self.host=HostModel(kic,mode,side);self.n=1;assert self.host.n==1
        self.dim=self.host.dim+1;self.rep=rep
        p=self.host.planets[0];row=self.host.parts[0][0].row
        fit=SimpleNamespace(row=row,names=self.host.names)
        self.win=Window(self.host.cfg['host'],step=(12 if fine else 24),fit=fit,
            data_path=OUT/'observations'/f"{p['koi']}_{side}.npz")
        sub=(11 if fine else 5) if p['cadence']=='SC' else (31 if fine else 15)
        self.win.transit.model=batman.TransitModel(self.win.transit.p,self.win.t,supersample_factor=sub,
              exp_time=EXPOSURE[p['cadence']]/86400*(1-1/sub))
        self.fold=Compressed(self.win)
    def decode(self,x):
        if not -8<x[-1]<-2:raise ValueError('depth scale')
        v,p,lp=self.host.decode(x[:-1])
        return v,np.r_[p,np.exp(x[-1])],lp

    def values(self,x,rep=None):
        v,p,lp=self.decode(x);g=self.win.grid(v[0],p[3]);sd=p[-1]
        if (rep or self.rep)=='fold':return self.fold.values(g,sd)
        base,a,G=self.win.terms(g)
        value=self.win.likelihood((base,a,G),sd).sum()-.5*self.win.norm.sum()
        return value,None,len(self.win.y)
    def logp(self,x):
        try:
            v,p,lp=self.decode(x)
            g=self.win.grid(v[0],p[3]);sd=p[-1]
            if self.rep=='fold':return lp+self.fold.values(g,sd)[0]
            return lp+self.win.likelihood(self.win.terms(g),sd).sum()
        except (ValueError,OverflowError,FloatingPointError):return -np.inf

def prepare():
    with release() as h:
        for kic in (5780885,10264660):
            cfg=json.loads((PILOT/'config'/f'{kic}.json').read_text())
            p=cfg['planets'][0]
            with np.load(PILOT/'observations'/(p['koi']+'.npz')) as d:
                for side in ('fit','test'):save_window(h,p,d,side)
if __name__=='__main__':prepare()
