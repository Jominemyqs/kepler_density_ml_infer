"""Exact unbinned extension of the pilot covariance on event-bin averages.

Orthogonal within-cell residuals have unit variance in formal-error units.
This is one specified extension; the fold does not identify that complement.
"""
import sys
import numpy as np
from scipy.sparse import csr_matrix
from scipy.linalg import cho_factor,cho_solve
from population_model import HostModel
from stageb_sampler import OUT,PILOT,run
from stageb_windows import EventTarget

class Empirical:
    def __init__(self,kic,rep,side='fit',fine=False):
        tmp=EventTarget(kic,'fold',side=side,fine=fine)
        self.host=tmp.host;self.win=tmp.win;self.dim=self.host.dim;self.n=1;self.rep=rep
        p=self.host.planets[0];wdata=self.win.data
        with np.load(PILOT/'observations'/(p['koi']+'.npz')) as f:
            use=f[side+'_bins'];K=f['calibration_cov'][np.ix_(use,use)];C=f[side+'_cov']
        self.nb=len(use);self.C=C;self.chol=cho_factor(C,lower=True)
        w=wdata['FLUX_DET_ERR']**-2; y=wdata['FLUX_DET']-1
        e=self.win.event;b=wdata['bin'];N=self.win.n;key=e*self.nb+b
        den=np.bincount(key,weights=w,minlength=N*self.nb).reshape(N,self.nb);s=np.sqrt(den)
        self.cell_weight=s
        self.obs_cell=np.bincount(key,weights=w*y,minlength=N*self.nb).reshape(s.shape)/np.where(s>0,s,1)
        idx=self.win.index;alpha=self.win.alpha;n=len(self.win.t)
        self.map=csr_matrix((np.r_[w*(1-alpha),w*alpha]/np.tile(s[e,b],2),
                             (np.tile(key,2),np.r_[idx,idx+1])),shape=(N*self.nb,n))
        self.prec=np.zeros((N,self.nb,self.nb));logdet=0.
        for j in range(N):
            active=np.flatnonzero(s[j]>0);loc=np.ix_(active,active);sub=K[loc]
            self.prec[j][loc]=np.linalg.inv(sub)-np.eye(len(active));logdet+=np.linalg.slogdet(sub)[1]
        self.norm=logdet+np.sum(np.log(2*np.pi/w));self.y2=w@(y*y)
        def sum2(a,b):return np.bincount(np.r_[idx,idx+1],weights=np.r_[a,b],minlength=n)
        self.rhs=sum2(w*y*(1-alpha),w*y*alpha)
        self.diag=sum2(w*(1-alpha)**2,w*alpha**2)
        self.cross=np.bincount(idx,weights=w*alpha*(1-alpha),minlength=n-1)
        self.npoints=len(w)
        denbin=den.sum(0)
        actual=np.sum(self.obs_cell*s,axis=0)/denbin
        np.testing.assert_allclose(actual+1,wdata['fold_y'],rtol=0,atol=2e-13)
        calculated=(s/denbin).T@(s/denbin)*K
        np.testing.assert_allclose(calculated,C,rtol=1e-12,atol=1e-21)

    def decode(self,x):return self.host.decode(x)
    def values(self,x):
        v,p,lp=self.decode(x);g=self.win.grid(v[0],p[3])
        proj=(self.map@g).reshape(self.obs_cell.shape)
        z=self.obs_cell-proj
        if self.rep=='fold':
            r=(z*self.cell_weight).sum(0)/(self.cell_weight**2).sum(0)
            Q=r@cho_solve(self.chol,r)
            return -.5*(Q+self.nb*np.log(2*np.pi)+2*np.log(np.diag(self.chol[0])).sum()),Q,self.nb
        Q=self.y2-2*self.rhs@g+self.diag@(g*g)+2*self.cross@(g[1:]*g[:-1])+np.einsum('eb,ebc,ec->',z,self.prec,z)
        return -.5*(Q+self.norm),Q,self.npoints
    def logp(self,x):
        try:return self.values(x)[0]+self.decode(x)[2]
        except (ValueError,OverflowError,FloatingPointError):return -np.inf

def main(kic,rep):
    model=Empirical(kic,rep)
    with np.load(PILOT/'refined'/f'{kic}_source.npz') as f:
        p=f['x'][:,::5].reshape(-1,model.dim)
    from stageb_compression import archival_pool
    tmp=EventTarget(kic,'fold')
    pp=archival_pool(tmp,np.random.default_rng(kic))[:,:-1]
    run(model,np.vstack([p,pp]),f'E_{kic}_{rep}',kic+4921+int(rep=='full'),cap=16000)
if __name__=='__main__':main(int(sys.argv[1]),sys.argv[2])
