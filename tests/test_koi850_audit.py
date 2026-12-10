"""KOI-850 audit checks on numerical integration, conditioning, and design identity."""
import json
import unittest
import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.special import logsumexp
from scipy.stats import halfnorm
from koi850_rv import Velocity,PERIOD,T0
from koi1_orbit import rv_shape
from koi850_fit import OUT,SOURCE,PhysicalTarget
from koi850_occultation import template,projection
from prospective_fit import paths

class AuditTests(unittest.TestCase):
    def test_amplitude_marginal(self):
        d=pd.DataFrame(dict(bjd=[0.,1.,2.,3.],VHelio=[10.,10.06,9.93,10.04],e_RV=[.03,.05,.08,.05]))
        v=Velocity(d,nodes=12)
        f=np.array([-.4,.6,-.1,.9])
        lw,_,_=v.moments(f)
        for j in [0,4,10]:
            wi=v.inv[j];y=d.VHelio.to_numpy()
            def ratio(K):
                g=f-(wi@f)/wi.sum();r=y-(wi@y)/wi.sum()
                return np.exp(wi@(r*g*K-.5*g*g*K*K))*halfnorm.pdf(K,scale=v.scale)
            self.assertAlmostEqual(np.exp(lw[j]-v.base[j]),quad(ratio,0,np.inf)[0],places=9)

    def test_circular_clock_and_sign(self):
        ph=np.array([0,.25,.5,.75,1.])
        np.testing.assert_allclose(rv_shape(T0+ph*PERIOD,0.,0.,T0,PERIOD),-np.sin(2*np.pi*ph),atol=1e-8)

    def test_occultation_projection(self):
        T=.1;t=np.arange(-.201,.202,.011);y=1+.003*t/T-.0003*template(t,T)
        a,g=projection(t,y,np.full(len(t),.0002),T)
        self.assertAlmostEqual(a/g,.0003/np.median(y[(abs(t)<2*T)&(template(t,T)==0)]),places=10)

    def test_quarter_dilution_likelihood(self):
        from koi850_field_stress import WhiteBlock,set_quarter_fractions
        from hier_events import integrated
        with paths(SOURCE):fit=PhysicalTarget(6291653,'full',scenario='source')
        fractions=np.linspace(.91,1,18)
        block=WhiteBlock(fit,None,fractions)
        set_quarter_fractions(fit,fractions)
        for x in np.load(SOURCE/'bridge_850.npz')['x'][::201]:
            v,p,prior=fit.decode(x)
            grid=fit.win.grid(v[0],1.)
            exact=integrated(block.stats(grid,p[-1]),p[-1])[4]
            self.assertAlmostEqual(exact,fit.logp(x)-prior-.5*fit.win.norm.sum(),places=7)

    def test_rv_weights_and_blocks(self):
        base=np.load(OUT/'weights_weak.npz');rv=np.load(OUT/'weights_rv.npz')
        L=np.load(OUT/'bridge_rv.npz')['logrv']
        for m in base.files:
            expected=np.log(base[m])+L[:,None]
            np.testing.assert_allclose(np.exp(expected-logsumexp(expected)),rv[m],atol=5e-12)
        with paths(SOURCE):
            target=PhysicalTarget(6291653,'full',scenario='blend95')
            control=PhysicalTarget(6291653,'full',scenario='source')
            x=np.load(OUT/'bridge_blend95.npz')['x'][0]
            v,p,lp=target.decode(x);u,q,lq=control.decode(x)
            np.testing.assert_allclose(target.win.grid(v[0],p[3]),.95*control.win.grid(u[0],q[3]),atol=1e-12)
            self.assertAlmostEqual(lp,lq)
        r=json.loads((OUT/'info_rv.json').read_text())
        self.assertEqual(r['supported'],30)

if __name__=='__main__':unittest.main()
