import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from koi98_window import Window, OUT, ROOT, BLOCKS
from koi97_event_noise import gaussian_window, EventNoise, Events

class WindowChecks(unittest.TestCase):
    def test_marginalization_at_all_orders(self):
        m=Window(98)
        with np.load(ROOT/'results/stellar_validation/98_blend_eclipse_1800.npz') as f:x=f['x'][1,150]
        v,p,_=m.fit.unpack(x); grid=m.grid(v,p[8])
        flux=1+np.interp(m.data['DT'],m.t,grid)
        fast=-2*m.likelihood(m.terms(grid),.018)
        for order in range(4):
            event=np.flatnonzero(m.data['order']==order)[0];ids=m.event==event
            s=m.data['FLUX_ERR'][ids]
            z=(m.data['FLUX'][ids]-flux[ids])/s
            B=np.polynomial.polynomial.polyvander(m.u[ids],order)*flux[ids,None]/s[:,None]
            depth=(flux[ids]-1)/s
            ref=gaussian_window(z,B,depth,.018)[0]
            self.assertAlmostEqual(ref,fast[event],places=6)
            # Independent dense determinant and solve on a small event slice.
            sel=np.linspace(0,len(z)-1,35,dtype=int)
            a=B[sel];d=depth[sel];y=z[sel]
            cov=np.eye(len(d))+.05**2*a@a.T+.018**2*np.outer(d,d)
            L=np.linalg.cholesky(cov)
            white=np.linalg.solve(L,y)
            exact=white@white+2*np.log(np.diag(L)).sum()
            self.assertAlmostEqual(gaussian_window(y,a,d,.018)[0],exact,places=6)

    def test_legacy_likelihood(self):
        m=Window(97,False,legacy_grid=True);ref=EventNoise(Events())
        x=np.load(ROOT/'results/koi97_model_diagnostics/event_noise_chain.npz')['chain'][0,20,:9]
        got=-2*m.likelihood(m.terms(m.grid(x[:8],1)),np.exp(x[-1])).sum()
        self.assertAlmostEqual(got,ref.evaluate(x),places=6)

    def test_complete_time_blocks(self):
        with np.load(OUT/'data_98.npz') as f:
            np.testing.assert_array_equal(np.sum([np.isin(f['quarter'],q) for q in BLOCKS],axis=0),1)
            self.assertEqual(len(np.unique(f['epoch'])),132)
            self.assertEqual([np.isin(f['quarter'],q).sum() for q in BLOCKS],[49,35,48])

if __name__=='__main__':unittest.main()
