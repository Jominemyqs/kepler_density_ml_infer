"""Numerical checks for error-scale inference, its measure, and holdout scoring."""
import unittest
import numpy as np
from scipy.stats import multivariate_normal,norm
from scipy.special import logsumexp
from koi98_scale import GP,Target,gram_likelihood,transport
from koi98_scale_sim import LogCellMarginal
from koi98_window_validate import samples

class ErrorScaleTests(unittest.TestCase):
    def test_overlapping_log_cells(self):
        # Uniform components on [0,2] and [1,3] with weights 1/4 and 3/4.
        mixture=LogCellMarginal(np.array([0.,1.]),np.array([2.,3.]))
        q=np.log(mixture.quantiles(np.array([.25,.75])))
        cdf=.25*np.clip(q/2,0,1)+.75*np.clip((q-1)/2,0,1)
        np.testing.assert_allclose(cdf,[.025,.16,.5,.84,.975])

    @classmethod
    def setUpClass(cls):
        cls.target=t=Target('98_all');m=t.model
        mask=np.zeros(len(m.event),bool)
        for j in [0,1]:
            ix=np.flatnonzero(m.event==j);mid=len(ix)//2
            mask[ix[np.r_[3:10,mid-4:mid+6,-7:-1]]]=True
        cls.gp=GP(t.tag,mask,t);cls.mask=mask
        v,p,_=t.decode(samples(t.tag)[1][0,64]);cls.grid=m.grid(v,p[8]);cls.sd=p[9]
    def test_dense_with_effects_and_white_scale(self):
        gp=self.gp;m=gp.m;dt=m.data['DT'][self.mask]*1440
        f=np.interp(dt/1440,m.t,self.grid)
        for kernel in (0,1,2):
            a=60 if kernel else 0
            for scale in [.82,1.,1.17]:
                l=gram_likelihood(gp,self.grid,self.sd,a,4.,kernel,scale)[0]
                for j in gp.events:
                    k=gp.event==j;t=dt[k];u=abs(t-t[:,None])/4*(np.sqrt(3) if kernel==2 else 1.)
                    B=np.polynomial.polynomial.polyvander(gp.args[3][k],m.data['order'][j])
                    D=np.c_[.05*(1+f[k,None])*B,self.sd*f[k]];y=gp.args[4][k]-f[k]
                    V=np.diag((scale*gp.args[2][k])**2)+(a*1e-6)**2*np.exp(-u)*(1+u if kernel==2 else 1)+D@D.T
                    expected=-.5*(y@np.linalg.solve(V,y)+np.linalg.slogdet(V)[1]+len(y)*np.log(2*np.pi))
                    self.assertAlmostEqual(l[j],expected,places=6)
    def test_log_noise_transport(self):
        for n in ([1.02,.51],[50,12],[248,29.7]):
            h=np.log(n);b=np.array([-80,90]);shift=.02
            f=lambda hh:np.log(transport(np.exp(hh),shift,b)[0])
            changed,j=transport(n,shift,b);old,back=transport(changed,-shift,b)
            np.testing.assert_allclose(old,n);self.assertAlmostEqual(j+back,0.,places=9)
            J=np.array([(f(h+v)-f(h-v))/2e-6 for v in np.eye(2)*1e-6])
            self.assertAlmostEqual(j,np.linalg.slogdet(J)[1],places=6)
    def test_predictive_evidence_ratio(self):
        # Scalar latent normal mean and two possible measurement variances.
        y=np.array([.3,-1.2,.7]);tau=1.3
        def evidence(x,sigma):
            V=np.eye(len(x))*sigma**2+np.ones((len(x),len(x)))*tau**2
            return multivariate_normal.logpdf(x,cov=V)
        def pred(sigma):
            v=1/(1/tau**2+2/sigma**2)
            return norm.logpdf(y[-1],v*y[:2].sum()/sigma**2,np.sqrt(sigma**2+v))
        delta=pred(.86)-pred(1.)
        self.assertAlmostEqual(delta,evidence(y,.86)-evidence(y,1.)-evidence(y[:2],.86)+evidence(y[:2],1.),places=10)

