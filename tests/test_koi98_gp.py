"""Direct dense checks of the GP kernels, simulation, and event marginalization."""
import unittest
import numpy as np
from scipy.linalg import cholesky,solve_triangular
from koi98_gp import GP,Target
from koi98_gp_sim import whiten
from koi98_gp_prediction import draw
from koi98_gp_fit import imaging_logratio
from koi98_window_validate import samples
from scipy.stats import norm

class TestCorrelatedEvents(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t=Target('98_all'); m=cls.m=cls.t.model
        x=samples('98_all')[1][0,42];v,p,_=cls.t.decode(x)
        cls.grid=m.grid(v,p[8]);cls.sd=p[9]
        # Select transit and OOT points plus real short pairs and gaps, two events.
        selected=np.zeros(len(m.event),bool)
        for j in [0,1]:
            ids=np.flatnonzero(m.event==j);k=len(ids)//2
            selected[ids[np.r_[2:14,k-4:k+7,-8:-1]]]=True
        cls.gp=GP('98_all',selected,cls.t);cls.mask=selected

    def test_exact_gaussian_and_whitening(self):
        for kernel in (1,2):
            amp,tau=64.,4.7;gp=self.gp;m=self.m
            l=gp.logs(self.grid,self.sd,amp,tau,kernel);dt=m.data['DT'][self.mask]*1440
            f=np.interp(dt/1440,m.t,self.grid);flux=gp.args[4]
            for j in gp.events:
                k=np.flatnonzero(gp.event==j);distance=abs(dt[k,None]-dt[k])
                u=distance/tau*(np.sqrt(3) if kernel==2 else 1.)
                K=(amp*1e-6)**2*np.exp(-u)*(1+u if kernel==2 else 1)+np.diag(gp.args[2][k]**2)
                B=np.polynomial.polynomial.polyvander(gp.args[3][k],m.data['order'][j])
                A=np.column_stack([.05*(1+f[k,None])*B,self.sd*f[k]])
                y=flux[k]-f[k];base=np.column_stack([y,A])
                w,ld=whiten(base,gp.gap[k],gp.args[2][k],kernel,amp,tau)
                np.testing.assert_allclose(w,solve_triangular(cholesky(K,lower=True),base,lower=True),atol=1e-7)
                self.assertAlmostEqual(ld,np.linalg.slogdet(K)[1],places=8)
                V=K+A@A.T;expected=-.5*(y@np.linalg.solve(V,y)+np.linalg.slogdet(V)[1]+len(y)*np.log(2*np.pi))
                self.assertAlmostEqual(expected,l[j],places=6)

    def test_stationary_draw(self):
        # Independent two-cadence events at different separations. Check variance,
        # covariance decay, and independence across the event reset.
        class Design:pass
        gp=Design();gp.event=np.repeat(np.arange(30000,dtype=np.int32),2)
        for kernel in [1,2]:
            for minutes in [1.,9.]:
                gp.gap=np.tile([0.,minutes],30000)
                a=draw(gp,50,5,kernel,np.random.default_rng(190+kernel)).reshape(-1,2)*1e6/50
                d=minutes/5*(np.sqrt(3) if kernel==2 else 1.)
                self.assertLess(abs(np.var(a)-1),.025)
                self.assertLess(abs(np.mean(a[:,0]*a[:,1])-np.exp(-d)*(1+d if kernel==2 else 1)),.025)
                self.assertLess(abs(np.mean(a[1:,0]*a[:-1,1])),.025)

    def test_n0_parity(self):
        gp=GP('98_all',target=self.t);m=self.m
        ref=m.likelihood(m.terms(self.grid),self.sd)-.5*m.norm
        for kernel in [1,2]:
            np.testing.assert_allclose(gp.logs(self.grid,self.sd,0,10,kernel),ref,rtol=0,atol=1e-6)

    def test_optical_chart_jacobian(self):
        from koi98_gp_image import optical
        x=np.r_[samples('98_all')[1][0,60],np.log([53.,12.])]
        z,j=optical(x);back,_=optical(z,True)
        np.testing.assert_allclose(back[0],x,atol=1e-11)
        eye=np.eye(len(x))*1e-5
        J=(optical(x+eye)[0]-optical(x-eye)[0])/(2e-5)
        self.assertAlmostEqual(np.linalg.slogdet(J)[1],j[0],places=6)

    def test_train_test_partition(self):
        for b in (1,2,3):
            t=Target(f'98_omit{b}');m=t.model
            test=GP(t.tag,~t.mask[m.event],t);train=GP(t.tag,t.mask[m.event],t)
            self.assertFalse(np.intersect1d(train.events,test.events).size)
            self.assertEqual(len(test.event)+len(train.event),len(m.event))

    def test_dilution_direction_jacobian(self):
        from koi98_gp_ridge import chart_ridge
        x=np.r_[samples('98_all')[1][0,72],np.log([53.,12.])]
        v,j=chart_ridge(x);back,jback=chart_ridge(v,True)
        np.testing.assert_allclose(x,back,atol=2e-12)
        self.assertAlmostEqual(j,jback,places=9)
        delta=1e-6*np.eye(len(x))
        J=np.stack([(chart_ridge(x+e)[0]-chart_ridge(x-e)[0])/(2e-6) for e in delta])
        self.assertAlmostEqual(np.linalg.slogdet(J)[1],j,places=6)

    def test_imaging_measure(self):
        f=.58;p=np.ones(10);p[8]=f
        delta=lambda v:2.5*np.log10(v/(1-v))
        d=1e-6
        expected=norm.pdf(f**-.5,1.3174,.0493)/norm.pdf(delta(f),.44,.1)*abs(((f+d)**-.5-(f-d)**-.5)/(delta(f+d)-delta(f-d)))
        self.assertAlmostEqual(np.exp(imaging_logratio(p)),expected,places=8)

