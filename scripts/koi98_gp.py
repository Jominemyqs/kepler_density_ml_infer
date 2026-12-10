"""Exact irregular-time GP and low-rank event likelihood for KOI-98."""
import ctypes
import json
import numpy as np
from numpy.ctypeslib import ndpointer
from koi98_window import ROOT
from koi98_window_mcmc import Target

OUT = ROOT/'results/koi98_correlated_noise'
OUT.mkdir(exist_ok=True)
# Bounds in log physical units. Identical for both kernels and all splits.
BOUNDS = np.log([[1.,250.], [.5,30.]])  # ppm, minutes (kernel scale)
TRI = np.tril_indices(6)

class GP:
    def __init__(self,tag,points=None,target=None,flux=None):
        self.target=Target(tag) if target is None else target
        m=self.target.model
        k=np.ones(len(m.event),bool) if points is None else points
        t=m.data['DT'][k]*1440
        self.event=np.ascontiguousarray(m.event[k],np.int32)
        gap=np.diff(t,prepend=t[0])
        gap[np.r_[True,np.diff(self.event)!=0]]=0.
        assert np.all(gap>=0)
        self.gap=np.ascontiguousarray(gap)
        self.args=[self.event,self.gap,*[np.ascontiguousarray(v[k]) for v in
            (m.data['FLUX_ERR'],m.u,m.y if flux is None else flux,m.index,m.alpha)]]
        self.events=np.unique(self.event)
        self.m=m
        self.core=ctypes.CDLL(str(OUT/'gp_stats.so')).gp_stats
        d=ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
        i=ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
        self.core.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_double,ctypes.c_double,i,d,d,d,d,i,d,d,d]
        self.core.restype=None

    def moments(self,grid,amp,tau,kernel):
        stats=np.zeros((self.m.n,22))
        self.core(len(self.event),kernel,amp*1e-6,tau,*self.args,grid,stats)
        gram=np.zeros((self.m.n,6,6))
        gram[:,TRI[0],TRI[1]]=stats[:,:21]
        gram[:,TRI[1],TRI[0]]=stats[:,:21]
        return gram,stats[:,21]

    def terms(self,grid,amp,tau,kernel):
        g,ld=self.moments(grid,amp,tau,kernel)
        B=.05*self.m.active
        M=np.eye(4)+g[:,1:5,1:5]*B[:,:,None]*B[:,None,:]
        rhs=np.stack([g[:,1:5,0]*B,g[:,1:5,5]*B],axis=-1)
        sol=np.linalg.solve(M,rhs)
        base=g[:,0,0]+ld+np.linalg.slogdet(M)[1]-(rhs[:,:,0]*sol[:,:,0]).sum(1)
        cross=g[:,0,5]-(rhs[:,:,1]*sol[:,:,0]).sum(1)
        dep=g[:,5,5]-(rhs[:,:,1]*sol[:,:,1]).sum(1)
        return base,cross,dep

    def logs(self,grid,sd,amp,tau,kernel):
        terms=self.terms(grid,amp,tau,kernel)
        return self.m.likelihood(terms,sd)-.5*np.bincount(self.event,minlength=self.m.n)*np.log(2*np.pi)

def jsonout(name,data):
    (OUT/name).write_text(json.dumps(data,indent=2,allow_nan=False))

