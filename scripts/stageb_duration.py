"""Use the second planet's log-duration proxy as an invertible chord coordinate."""
import sys
import numpy as np
from scipy.special import ndtr,ndtri
from population_model import HostModel
from population_data import OUT as PILOT
from stageb_sampler import run,OUT

class Duration:
    def __init__(self,kic):
        self.base=HostModel(kic,'source')
        self.n,self.dim=self.base.n,self.base.dim
        assert self.n==2 and self.base.planets[1]['group']=='multiplanet'
    def lower(self,x):
        p1,p2=self.base.planets
        h1,k1=p1['ECC_PRIOR_PARAM']*x[...,6:8].T
        h2,k2=p2['ECC_PRIOR_PARAM']*x[...,11:13].T
        g1=(1+k1)/np.sqrt(1-h1*h1-k1*k1)
        g2=(1+k2)/np.sqrt(1-h2*h2-k2*k2)
        c1=ndtr(x[...,3])
        return x[...,0]+1.5*np.log10((1+np.exp(x[...,4]))**2*(1-c1*c1))+3*np.log10(g2/g1)-3*np.log10(1+np.exp(x[...,9]))
    def forward(self,x):
        u=x.copy();c=ndtr(x[...,8]);u[...,8]=self.lower(x)-1.5*np.log1p(-c*c)/np.log(10)
        return u
    def inverse(self,u):
        gap=u[8]-self.lower(u)
        if not np.isfinite(gap) or gap<=0:raise ValueError('duration outside chart')
        c=np.sqrt(-np.expm1(-np.log(10)/1.5*gap))
        if not 0<c<1:raise ValueError('invalid chord')
        x=u.copy();z=ndtri(c);x[8]=z
        jac=np.log(3/np.log(10))+np.log(c)-.5*(np.log(2*np.pi)+z*z)-np.log1p(-c*c)
        return x,jac
    def decode(self,u):
        x,j=self.inverse(u);v,p,lp=self.base.decode(x)
        return v,p,lp-j
    def logp(self,u):
        try:
            x,j=self.inverse(u);return self.base.logp(x)-j
        except (ValueError,FloatingPointError,OverflowError):return -np.inf

def main(k,version):
    m=Duration(k)
    groups=[]
    for path in [PILOT/'refined'/f'{k}_source.npz',OUT/'chains'/f'multi_{k}.npz',OUT/'chains'/f'multi_{k}_rep.npz']:
        with np.load(path) as d:
            x=d['x'][:,::7].reshape(-1,m.dim);groups.append(m.forward(x))
    run(m,np.vstack(groups),f'duration_{k}_{version}',k+3917+53011*version,cap=32000)
if __name__=='__main__':main(int(sys.argv[1]),int(sys.argv[2]))
