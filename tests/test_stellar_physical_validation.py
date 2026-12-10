import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.stats import norm

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from stellar_mcmc import Fit
from stellar_observations import make_fold
from stellar_scoring import crps, external

class StellarValidationTests(unittest.TestCase):
    def test_disjoint_predictive_data(self):
        t=np.tile(np.linspace(-.99,.99,100),40)
        epochs=np.repeat(np.arange(40),100)
        f=1+.001*np.cos(t)+.00003*epochs
        fold=make_fold(t,f,np.full(len(t),.001),epochs,np.linspace(-1,1,5))
        idx=fold['split'][epochs]==2
        self.assertEqual(fold['test_npoints'],sum(idx))
        self.assertEqual(sum(fold[f'block{i}_npoints'] for i in range(1,6)),sum(idx))
        self.assertTrue(np.allclose(fold['test_y'],f[idx].reshape(-1,4,25).mean((0,2))))
        # Changing held-out flux cannot move fitted data or calibration covariance.
        f[idx]+=.001; other=make_fold(t,f,np.full(len(t),.001),epochs,np.linspace(-1,1,5))
        for name in ('fit_y','fit_white','fit_event','calibration_cov'):
            np.testing.assert_array_equal(other[name],fold[name])
        np.linalg.cholesky(fold['fit_event'])
        np.testing.assert_allclose(fold['fit_p4'].sum(1),1)

    def test_chart_and_dilution(self):
        m=Fit(98,'blend_eclipse'); x=np.array([2.35,-.8,-3.,0.,0.,0.,0.,0.,0.])
        v,p,_=m.unpack(x)
        np.testing.assert_allclose(v[0],np.log10(p[0])+3*np.log10((1+p[6])/np.sqrt(1-p[5]**2-p[6]**2)))
        self.assertAlmostEqual(p[-1],1/(1+10**(-.4*.44)))
        f=m.evaluate(x)[0]
        pristine=Fit(98,'event_eclipse').evaluate(x[:-1])[0]
        np.testing.assert_allclose(f,1+p[-1]*(pristine-1))
        x[6]=1000;self.assertEqual(m.logp(x),-np.inf)

    def test_scoring(self):
        a=np.array([2.,4.,5.,8.])
        self.assertAlmostEqual(crps(a,3.),abs(a-3).mean()-.5*abs(a[:,None]-a).mean())
        z=external(np.full((4,100),40.),40.,2.,np.random.default_rng(123))
        self.assertAlmostEqual(z['log_score'],norm.logpdf(40,40,2))
        self.assertAlmostEqual(z['crps'],2*(np.sqrt(2)-1)/np.sqrt(np.pi),delta=.02)

if __name__=='__main__':unittest.main()
