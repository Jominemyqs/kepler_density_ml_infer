import unittest
import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal
from scipy.special import logsumexp,log_ndtr
from koi1_inputs import P,T0,OUT
from koi1_orbit import rv_shape,mean_anomaly,RV,eclipse,ECL_INV
from koi1_fit import Model
from koi1_chart import ShapeChart

class OrbitTests(unittest.TestCase):
    def test_circular_sign_and_clock(self):
        np.testing.assert_allclose(rv_shape(T0+P*np.array([0,.25,.5,.75]),0,0),[0,-1,0,1],atol=2e-9)
        self.assertAlmostEqual(rv_shape(np.array([T0]),.06,-.035)[0],.06,places=11)
        with np.load(OUT/'data_1.npz') as d:
            self.assertEqual(len(d['epoch']),417)
            self.assertTrue(np.all(d['FLUX_ERR']>0))
            self.assertEqual(len(d['DT']),226915)
    def test_timing_has_no_pure_k_information(self):
        np.testing.assert_allclose(eclipse(0,np.array([-.3,-.05,0,.05,.3])),np.repeat(eclipse(0,0),5),atol=1e-10)
        self.assertGreater(np.linalg.inv(ECL_INV)[0,1],0)
    def test_rv_dense_marginalization(self):
        r=RV(4);g=pd.read_csv(OUT/'rv_design.csv');g=g[g.use]
        nodes,weights=np.polynomial.legendre.leggauss(4)
        jit=np.exp(np.log(.3)+(nodes+1)/2*np.log(60/.3))
        def dense(h,k):
            f=rv_shape(g.bjd.to_numpy(),h,k)
            i=(g.instrument=='HIRES').to_numpy()
            X=np.column_stack([f,(g.bjd-2455000)/365.25,i,~i])
            S=np.diag(np.array([250,50,1000,1000])**2);vals=[]
            for j,a in enumerate(jit):
                for l,b in enumerate(jit):
                    variance=g.error.to_numpy()**2+np.where(i,a,b)**2
                    prec=np.linalg.inv(S)+(X.T/variance)@X
                    cov=np.linalg.inv(prec);mu=cov@(X.T@(g.rv.to_numpy()/variance))
                    vals.append(multivariate_normal.logpdf(g.rv,cov=np.diag(variance)+X@S@X.T)+
                                log_ndtr(mu[0]/np.sqrt(cov[0,0]))+np.log(weights[j]*weights[l]/4))
            return logsumexp(vals)
        self.assertAlmostEqual(dense(.012,-.02)-dense(0,0),r.loglike(.012,-.02)-r.loglike(0,0),places=5)
    def test_model_and_proposal_measure(self):
        m=Model('O4');chart=ShapeChart(m)
        z=np.zeros(len(m.ix));z[7]=.6
        y=chart.forward(z);back,jac=chart.inverse(y)
        np.testing.assert_allclose(back[0],z,atol=1e-10)
        eps=1e-5
        J=np.stack([(chart.inverse(y+v)[0][0]-chart.inverse(y-v)[0][0])/(2*eps) for v in eps*np.eye(len(z))])
        self.assertAlmostEqual(np.linalg.slogdet(J)[1],jac.item(),places=5)
        v,p,_=m.decode(z);g=(1+p[6])/np.sqrt(1-p[5]**2-p[6]**2)
        self.assertAlmostEqual(10**v[0],p[0]*g**3,places=7)
        self.assertFalse(set(m.m.data['quarter'][m.mask]) & set(m.m.data['quarter'][~m.mask]))
        self.assertEqual(len(np.unique(m.m.data['quarter'][~m.mask])),5)

    def test_finite_inclination_timing_limit(self):
        from koi1_clock import timing
        for h,k in [(0.,0.),(.003,-.06),(-.001,.1)]:
            _,shift=timing(1530.,0.,h,k)
            self.assertLess(abs(shift),.02)
        dt,_=timing(1530.,.84,0.,0.)
        self.assertAlmostEqual(dt,37/60,places=5)

    def test_depth_projection_variance_after_baseline_integration(self):
        # Analytic variance of the projected residual under the event model.
        rng=np.random.default_rng(83901)
        n=11;t=np.linspace(-1,1,n);f=-.015*np.exp(-8*t*t)
        design=(1+f[:,None])*np.stack([np.ones(n),t],axis=1)
        cov=np.diag(np.linspace(.001,.002,n)**2)+.05**2*design@design.T
        u=np.linalg.solve(cov,f);g=f@u;sd=.047
        total=cov+sd**2*np.outer(f,f)
        self.assertAlmostEqual(float(u@total@u/(g*(1+sd**2*g))),1.,places=9)
        draws=rng.multivariate_normal(np.zeros(n),total,3000)
        z=draws@u/np.sqrt(g*(1+sd**2*g))
        self.assertLess(abs(np.mean(z*z)-1),.08)
