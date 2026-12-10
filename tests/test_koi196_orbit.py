import unittest
import numpy as np
from scipy.special import logsumexp,log_ndtr
from koi196_fit import Kepler41
from koi196_orbit import OUT, P, T0,velocity,phase_shift,shape
from koi1_orbit import rv_shape
import pandas as pd

class Kepler41Checks(unittest.TestCase):
    def test_independent_samples(self):
        d=np.load(OUT/'data_196.npz')
        self.assertEqual(list(np.unique(d['quarter'])),[4,5,6,7])
        self.assertEqual(len(d['epoch']),151)
        np.testing.assert_allclose(d['TIME']-d['DT'],T0+P*d['epoch'][d['event']],atol=1.e-8,rtol=0.)
        from astropy.io import fits
        from koi196_orbit import SRC
        for q in (1,2):
            with fits.open(SRC/f'q{q}.fits') as f:
                self.assertEqual(f[0].header['KEPLERID'],9410930)
                self.assertLess(np.nanmax(f[1].data['TIME']),np.min(d['TIME']))
    def test_one_instrument_marginal_against_dense(self):
        rv=velocity(nodes=12);ts=2454833+T0;df=pd.read_csv(OUT/'rv_design.csv').query('use')
        # Marginal untruncated Gaussian covariance, then probability that K>0.
        def dense(h,k):
            shape=rv_shape(df.bjd.values,h,k,ts,P);y=df.rv.values
            X=np.column_stack([np.ones(len(df)),(df.bjd.values-2455000)/365.25,shape])
            V=np.diag([1000**2,50**2,250**2])
            x,w=np.polynomial.legendre.leggauss(12)
            terms=[]
            for z in x:
                jitter=.3*(60/.3)**((z+1)/2)
                D=np.diag(df.error.values**2+jitter**2)
                C=D+X@V@X.T
                post=np.linalg.inv(np.linalg.inv(V)+X.T@np.linalg.solve(D,X))
                mu=post@X.T@np.linalg.solve(D,y)
                terms.append(-.5*(y@np.linalg.solve(C,y)+np.linalg.slogdet(C)[1])+log_ndtr(mu[2]/np.sqrt(post[2,2])))
            return logsumexp(terms,b=w/2)
        a=rv.loglike(.02,-.21,ts);b=rv.loglike(0.,0.,ts)
        self.assertEqual(a,rv.loglike(.02,-.21,ts))
        self.assertAlmostEqual(a-b,dense(.02,-.21)-dense(0.,0.),places=7)
    def test_duration_and_phase(self):
        d=2.4/24
        np.testing.assert_allclose(shape(np.array([0,d/(2*P),-d/P]),0,d,.2),[1,0,0],atol=1e-12)
        self.assertAlmostEqual(phase_shift(0.,.25),31/(86400*P))
        self.assertAlmostEqual((phase_shift(.00001,0.)-phase_shift(-.00001,0.))/.00002,2/np.pi,places=7)
    def test_scenario_invariance(self):
        models=[Kepler41(i) for i in ('O0','O2pub','O3','O4pub','O5')]
        grids=[];lps=[]
        for m in models:
            z=np.zeros(len(m.ix));v,p,lp=m.decode(z)
            self.assertEqual(p[5],0);self.assertEqual(p[6],0)
            grids.append(m.m.grid(v,p[8]));lps.append(lp)
            self.assertEqual(set(m.m.data['quarter'][~m.mask]),{6,7})
        for g in grids[1:]:np.testing.assert_allclose(grids[0],g)
        self.assertAlmostEqual(lps[3]-lps[4],lps[1]+lps[2]-2*lps[4])

