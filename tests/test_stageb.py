import tempfile
from pathlib import Path
import unittest
from types import SimpleNamespace
import numpy as np
from scipy.stats import multivariate_normal
from stageb_windows import Window,Compressed
from stageb_sampler import MixtureChart
from population_model import HostModel
from population_data import OUT as PILOT

class StageBTests(unittest.TestCase):
    def test_projected_and_full_normal(self):
        rng=np.random.default_rng(2980);m=HostModel(5780885,'source')
        e=np.repeat(np.arange(3),16);b=np.tile(np.repeat(np.arange(4),4),3)
        t=np.tile(np.linspace(-.14,.14,16),3)+rng.normal(0,.0001,len(e))
        err=rng.uniform(.0006,.001,len(e));T=1+.005*np.sin(23*t);orders=np.array([0,1,3])
        y=1-.006*np.exp(-(t/.07)**2)+rng.normal(0,err)
        l=(err/T)**-2;den=np.bincount(b,weights=l);S=np.eye(4)[b].T*(l/den[b]/T)
        data=dict(event=e,bin=b,FLUX_ERR=err,TREND=T,FLUX_DET_ERR=err/T,DT=t,FLUX=y,epoch=[1,2,3],
            order=orders,width=.2,fold_y=S@y)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'s.npz';np.savez(path,**data)
            win=Window(97,data_path=path,fit=SimpleNamespace(row=m.parts[0][0].row,names=m.names))
        g=-.006*np.exp(-(win.t/.07)**2);f=np.interp(t,win.t,g);sd=.026
        U=np.zeros((len(t),15))
        for j in range(3):
            mask=(e==j)
            for pow in range(1+orders[j]):U[mask,5*j+pow]=.05*(1+f[mask])*(t[mask]/.2)**pow
            U[mask,5*j+4]=sd*f[mask]
        C=np.diag(err**2)+U@U.T
        ll=win.likelihood(win.terms(g),sd).sum()-.5*win.norm.sum()
        self.assertAlmostEqual(ll,multivariate_normal.logpdf(y,mean=1+f,cov=C),places=6)
        mock=Compressed(win);pred,cov=mock.moments(g,sd)
        np.testing.assert_allclose(pred,S@(1+f),atol=1e-13)
        np.testing.assert_allclose(cov,S@C@S.T,atol=2e-16)
        self.assertAlmostEqual(mock.values(g,sd)[0],multivariate_normal.logpdf(S@y,mean=pred,cov=S@C@S.T),places=8)

    def test_proposal_jacobian(self):
        rng=np.random.default_rng(114);dim=6
        p=MixtureChart(rng.normal(size=(1400,dim)),SimpleNamespace(dim=dim),144)
        x=p.draw(5,rng);z,j=p.chart.transform(x)
        np.testing.assert_allclose(p.chart.transform(z,inverse=True),x,atol=1e-9)
        v=x[0];step=np.eye(dim)*1.e-6
        grad=(p.chart.transform(v+step)[0]-p.chart.transform(v-step)[0])/(2e-6)
        self.assertAlmostEqual(j[0],np.linalg.slogdet(grad)[1],places=6)
        u=np.linalg.solve(p.L,(z-p.center).T).T
        np.testing.assert_allclose(p.logq(x),p.dist.logpdf(u)+j[0:5]-p.ld)

    def test_preregistered_rows(self):
        from stageb_sampler import OUT
        for tag in ['K00097.01','K00098.01']:
            d=np.load(PILOT/'observations'/(tag+'.npz'))
            for code,side in [(1,'fit'),(2,'test')]:
                with np.load(OUT/'observations'/f'{tag}_{side}.npz') as win:
                    np.testing.assert_array_equal(d['epoch'][d['split']==code],win['epoch'])
                    np.testing.assert_allclose(win['fold_y'],d[side+'_y'])
                    self.assertEqual(len(np.unique(win['row_index'])),len(win['row_index']))

    def test_empirical_orthogonal_complement(self):
        from stageb_empirical import Empirical
        m=Empirical(5780885,'full');x=m.host.start
        v,p,_=m.decode(x);g=m.win.grid(v[0],p[3])
        w=m.win;d=w.data;r=(d['FLUX_DET']-1-np.interp(d['DT'],w.t,g))/d['FLUX_DET_ERR']
        b=d['bin'];e=w.event
        key=e*m.nb+b
        z=np.bincount(key,weights=r/d['FLUX_DET_ERR'],minlength=w.n*m.nb).reshape(w.n,m.nb)/np.where(m.cell_weight>0,m.cell_weight,1)
        Q=r@r+np.einsum('eb,ebc,ec->',z,m.prec,z)
        np.testing.assert_allclose(Q,m.values(x)[1],rtol=2e-10)

    def test_shared_duration_change_of_measure(self):
        from stageb_duration import Duration
        m=Duration(12252424);x=m.base.start.copy();x[6:8]=[.3,-.4];x[11:13]=[.5,-.2]
        for z in [-2.,0.,1.4]:
            x[8]=z;u=m.forward(x);xx,j=m.inverse(u)
            np.testing.assert_allclose(x,xx,atol=3e-12)
            delta=np.eye(m.dim)[8]*1e-5
            numerical=(m.forward(x+delta)[8]-m.forward(x-delta)[8])/2e-5
            self.assertAlmostEqual(np.log(numerical),j,places=6)
            self.assertAlmostEqual(m.logp(u)+j,m.base.logp(x),places=6)

