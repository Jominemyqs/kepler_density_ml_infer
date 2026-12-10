"""Recover a poor importance bridge with an independent four-chain physical proposal."""
import json
import sys
import numpy as np
from scipy.special import logsumexp
from hier_events import (OUT,identify,paths,EventTarget,Block,reduce_events,SCALES,
                         FRACTIONS,NOISE,NQ,MIX,integrated,Prediction,quantile)
from stageb_assess import take
import stageb_sampler
import pandas as pd


class Component:
    def __init__(self,target,h):
        self.base=target
        self.b=Block(target)
        self.dim=target.dim
        self.n=target.n
        self.decode=target.decode
        self.scale=SCALES[(h%6)//2]
        self.f=FRACTIONS[h%2]
        self.amp,self.tau=NOISE[h//6]
        self.amp*=np.median(target.win.data['FLUX_ERR'])*1e6

    def logp(self,x):
        try:
            v,p,lp=self.decode(x)
            g,ld=self.b.gp.moments(self.base.win.grid(v[0],p[3]),self.amp,self.tau,1)
            B,a,G=reduce_events(g,ld,self.base.win.active,p[-1],self.b.q,self.scale,self.f)
            var=self.f*p[-1]**2
            return lp-.5*np.sum(B+np.log1p(var*G)-var*a*a/(1+var*G))
        except (ValueError,OverflowError,FloatingPointError):
            return -np.inf


def run(host,model):
    from hier_events import calc,analyze
    source,row,k,tag=identify(host)
    ix,_=MIX[model]
    h=int(ix[np.argmax(np.load(OUT/f'weights_{host}.npz')[model].sum(0))])
    name=f'{host}_{model}_h{h}'
    with paths(source):
        target=EventTarget(k,'full')
    with np.load(source/'chains'/(tag+'.npz')) as chain:
        pool=chain['x'][:,::2].reshape(-1,target.dim)
    with paths(OUT):
        stageb_sampler.run(Component(target,h),pool,name,534101+host+h,cap=16000)
    calc(host,name)
    analyze(host,name,model,h)

if __name__=='__main__':run(int(sys.argv[1]),sys.argv[2])

