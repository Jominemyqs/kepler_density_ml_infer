"""Gaussian conditioning, covariance propagation, leakage and host separation."""
import unittest
import numpy as np
from scipy.stats import multivariate_normal
from prospective_fit import OLD, OUT, selection
from prospective_predict import gaussian_stats, baseline_update, Prediction
from stageb_windows import EventTarget

class ProspectiveTests(unittest.TestCase):
    def test_schur_and_full_uncertainty(self):
        rng=np.random.default_rng(481)
        e=np.repeat([0,1],9)
        X=rng.normal(size=(18,3))*.02
        scale=rng.uniform(.008,.011,len(e))
        r=rng.normal(size=len(e))*scale
        depth=np.tile([0,0,0,0,.003,.008,.013,.006,.001],2)
        oot=depth==0
        mu,V=baseline_update(X[oot],r[oot],scale[oot],e[oot],2)
        for i in [0,1]:
            sel=e==i;out=oot[sel]
            U=np.column_stack([X[sel],depth[sel]])
            C=np.diag(scale[sel]**2)+U@U.T
            cross=C[np.ix_(~out,out)]
            K=C[np.ix_(out,out)]
            want=cross@np.linalg.solve(K,r[sel][out])
            schur=C[np.ix_(~out,~out)]-cross@np.linalg.solve(K,cross.T)
            B=X[sel][~out]
            np.testing.assert_allclose(B@mu[i],want,atol=1e-13)
            A=np.column_stack([B@np.linalg.cholesky(V[i]),depth[sel][~out]])
            cov=np.diag(scale[sel][~out]**2)+A@A.T
            np.testing.assert_allclose(cov,schur,atol=1e-14)
            self.assertTrue(np.all(np.diag(B@V[i]@B.T)>0))
            q,ll,ir,_=gaussian_stats(r[sel][~out]-want,scale[sel][~out],A,np.zeros(sum(~out),int),1)
            dense=multivariate_normal.logpdf(r[sel][~out],mean=want,cov=schur)
            self.assertAlmostEqual(ll[0],dense,places=9)
            self.assertAlmostEqual(ll[0]+multivariate_normal.logpdf(r[sel][out],cov=K),
                                   multivariate_normal.logpdf(r[sel],cov=C),places=9)

    def test_no_inner_flux_in_baseline_update(self):
        model=EventTarget(5780885,'full','test')
        pred=Prediction(model)
        self.assertFalse((pred.inner & pred.oot).any())
        model.win.y=model.win.y.copy()
        model.win.y[pred.inner]+=1
        changed=Prediction(model)
        np.testing.assert_array_equal(pred.beta,changed.beta)
        np.testing.assert_array_equal(pred.cov,changed.cov)

    def test_fit_ratios_and_empty_support(self):
        target=EventTarget(5780885,'full')
        with np.load(OLD/'chains/A_5780885_full.npz') as z:x=z['x'][0,0]
        prediction=Prediction(target)
        f,B,sd=prediction.fields(x)
        win=target.win
        _,ll,_,_=gaussian_stats(win.y-f,win.data['FLUX_ERR'],np.column_stack([B,sd*f]),win.event,win.n)
        self.assertAlmostEqual(ll.sum(),target.values(x,'full')[0],places=6)
        prediction.inner[:]=False
        self.assertEqual(prediction.inner_scores(x)[0],{})

    def test_alternative_log_likelihood_ratios(self):
        from prospective_sensitivity_refit import alternate
        target=EventTarget(5780885,'full')
        with np.load(OLD/'chains/A_5780885_full.npz') as data:
            draws=data['x'][:,0]
        pred=Prediction(target)
        exact=[pred.fit_sensitivity(x) for x in draws]
        self.assertTrue(all(v[2] for v in exact))
        for j,scenario in enumerate(['formal_sigma_times_1.10','conditional_baseline_mean_only']):
            alternative=alternate(5780885,scenario)
            constants=[alternative.logp(x)-target.logp(x)-v[j] for x,v in zip(draws,exact)]
            self.assertLess(np.ptp(constants),2e-5)

    def test_released_rows_time_disjoint(self):
        for host in selection().query('selected').host:
            key=f'K{host:05d}.01'
            path=OUT/'observations'
            with np.load(path/(key+'.npz')) as design:
                early,fit,test=[design['epoch'][design['split']==i] for i in (0,1,2)]
            self.assertLess(max(early),min(fit))
            self.assertLess(max(fit),min(test))
            with np.load(path/(key+'_fit.npz')) as a,np.load(path/(key+'_test.npz')) as b:
                np.testing.assert_array_equal(a['epoch'],fit)
                np.testing.assert_array_equal(b['epoch'],test)
                self.assertEqual(len(np.intersect1d(a['row_index'],b['row_index'])),0)

    def test_host_disjoint_and_splits(self):
        rows=selection()
        selected=rows[rows.selected]
        self.assertEqual(len(selected),4)
        self.assertEqual(set(selected.status),{'eligible unselected'})
        self.assertEqual(len(set(selected.source)),2)
        self.assertEqual(selected.cadence.value_counts().to_dict(),{'SC':2,'LC':2})
        self.assertTrue((selected.n==1).all())
if __name__=='__main__':unittest.main()

