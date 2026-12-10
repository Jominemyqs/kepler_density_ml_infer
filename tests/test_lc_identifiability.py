import json
import unittest
import numpy as np
from lc_design import OUT,PREV,axis,candidates,event_metrics,oot_information
from lc_recovery import curve,posterior,settings
from lc_validate import Pooled,environment
from prospective_predict import Prediction,gaussian_stats


class CadenceChecks(unittest.TestCase):
    def test_disjoint(self):
        rows=candidates(); prior=__import__('pandas').read_csv(PREV/'selection.csv')
        chosen=rows[rows.chosen]
        self.assertEqual(chosen.cadence.value_counts().to_dict(),{'LC':2,'SC':1})
        self.assertFalse(chosen.kic.isin(prior[prior.selected | (prior.status!='eligible unselected')].kic).any())

    def test_exposure_and_sparse_design(self):
        p=dict(NEA_DURATION_HR=3.,NEA_ROR=.1,NEA_IMPACT=.4,NEA_PERIOD=4.,release_width=.25,cadence='LC')
        t=np.arange(-3,4)*.02043
        rec=event_metrics(t,np.full(len(t),.001),p)
        self.assertLessEqual(rec['duration_efficiency'],1+1e-10)
        self.assertGreater(rec['impact_efficiency'],0)
        self.assertFalse(rec['adequate'])
        self.assertEqual(oot_information(t[:2],np.full(2,.001)),0.)
        a=axis(4.,.125,.4,.1)
        self.assertAlmostEqual(4/np.pi*np.arcsin(np.sqrt((1.1**2-.4**2)/(a*a-.4**2))),.125)

    def test_synthetic_grid_dense(self):
        p=dict(NEA_PERIOD=4.,NEA_ROR=.1)
        t=np.linspace(-.12,.12,11);s=np.linspace(.0009,.0011,len(t))
        B=(t[:,None]/.25)**np.arange(4)
        y=curve(t,p,3.,.25)[None,:]
        for model in ['M0','M1']:
            test=posterior(p,[(0,t,s,B)],[y],2.8,3.2,9,4,model)[0]
            edges=np.linspace(2.8,3.2,10); grid=(edges[1:]+edges[:-1])/2
            ll=[]
            for l in grid:
                vals=[]
                for b in [.25,.75]:
                    f=curve(t,p,l,b);U=(1+f[:,None])*B*settings(model)
                    for ls in -8+(np.arange(4)+.5)*1.5:
                        C=np.diag(s*s)+U@U.T+np.outer(f,f)*np.exp(2*ls)
                        v=y[0]-f
                        vals.append(-.5*(v@np.linalg.solve(C,v)+np.linalg.slogdet(C)[1]))
                ll.append(np.logaddexp.reduce(vals))
            w=np.exp(ll-np.logaddexp.reduce(ll))
            np.testing.assert_allclose(test,10**np.interp([.025,.16,.5,.84,.975],np.r_[0,w.cumsum()],edges))

    def test_pooled_covariance(self):
        k=int(candidates().query("chosen and cadence=='LC'").iloc[0].kic)
        with environment(Pooled):
            m=Pooled(k,'full');p=Prediction(m)
            with np.load(OUT/'chains'/f'{k}_source_init.npz') as z:x=np.r_[z['x'][0,0],-5.]
            f,B,sd=p.fields(x);w=m.win
            q,ll,_,_=gaussian_stats(w.y-f,w.data['FLUX_ERR'],np.column_stack([B,f*sd]),w.event,w.n)
            self.assertAlmostEqual(ll.sum(),m.values(x)[0],places=5)
            np.testing.assert_array_equal(B[:,2:],0)

if __name__=='__main__':unittest.main()

