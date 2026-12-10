import unittest
import numpy as np
from scipy.stats import multivariate_normal
from koi1_season_validation import marginal,design

class QuarterDepthTests(unittest.TestCase):
    def test_marginal_joint_and_heldout(self):
        rng=np.random.default_rng(1907)
        X=rng.normal(0,.2,(13,4));noise=rng.uniform(.4,1.,13);y=rng.normal(size=13)
        cov=np.diag(noise)+X@X.T
        self.assertAlmostEqual(marginal(y,noise,X),multivariate_normal.logpdf(y,cov=cov),places=10)
        a=slice(0,8);b=slice(8,None)
        mean=cov[b,a]@np.linalg.solve(cov[a,a],y[a])
        schur=cov[b,b]-cov[b,a]@np.linalg.solve(cov[a,a],cov[a,b])
        self.assertAlmostEqual(marginal(y,noise,X)-marginal(y[a],noise[a],X[a]),
                               multivariate_normal.logpdf(y[b],mean,cov=schur),places=10)
    def test_quarter_and_catalog_conditioning(self):
        q=np.array([3,5,7,9]);train=np.array([1,0,0,1],bool);crowd=np.array([.99,.98,.97,.96])
        X,_=design(q,crowd,train,'roll');self.assertTrue(np.array_equal(X[0],X[2]))
        _,off=design(q,crowd,train,'crowding')
        changed=crowd.copy();changed[~train]=.85
        _,other=design(q,changed,train,'crowding')
        np.testing.assert_array_equal(off[train],other[train])
        self.assertAlmostEqual(np.sum(off[train]),0.)

