"""Cross-check Gaussian reductions, shared-quarter transfer and release likelihood."""
import unittest
import numpy as np
from scipy.linalg import block_diag
from scipy.stats import multivariate_normal
from hier_events import MIX,Block,EventTarget,identify,integrated,paths,reduce_events
from hier_predict import noise_block
from hier_recovery import covariance


class HierarchyTests(unittest.TestCase):
    def test_quarter_rank_and_future_conditional(self):
        rng=np.random.default_rng(55271)
        groups=np.array([4,4,6])
        n=7
        t=np.linspace(-.035,.035,n)
        sigma=np.linspace(.003,.004,n)
        noise=covariance(t,sigma,.004,2)
        active=np.ones((3,4),bool)
        active[1,2:]=False
        r=rng.normal(0,.009,(3,n))
        depth=np.tile(-.05*np.maximum(1-abs(t)/.023,0),(3,1))
        sd=.055;scale=.01
        stats=[];covariances=[];quartercols=[]
        frac=.5
        for e,q in enumerate(groups):
            B=(1+depth[e,:,None])*(t[:,None]/.04)**np.arange(4)
            A=B*active[e]*[.05,scale,scale,scale]
            Z=np.column_stack([r[e],B,depth[e]])
            g=(Z.T@np.linalg.solve(noise,Z))[None,:,:]
            ld=np.array([np.linalg.slogdet(noise)[1]+n*np.log(2*np.pi)])
            stats.append(reduce_events(g,ld,active[e:e+1],sd,groups[e:e+1],scale,frac))
            covariances.append(noise+A@A.T+(1-frac)*sd**2*np.outer(depth[e],depth[e]))
            quartercols.append(np.column_stack([depth[e]*(q==i)*sd*np.sqrt(frac) for i in (4,6)]))
        def exact(ids):
            U=np.vstack([quartercols[i] for i in ids])
            K=block_diag(*[covariances[i] for i in ids])+U@U.T
            return multivariate_normal.logpdf(r[ids].ravel(),cov=K)
        def reduced(ids):
            st=np.sum([stats[i] for i in ids],axis=0)
            return integrated(np.stack([st,st]),sd)[1]
        full=[0,1,2];fit=[0]
        self.assertAlmostEqual(reduced(full),exact(full),places=8)
        self.assertAlmostEqual(reduced(full)-reduced(fit),exact(full)-exact(fit),places=8)
        self.assertGreater(abs(reduced(full)-sum(reduced([i]) for i in full)),1e-3)

    def test_observed_m0_and_weights(self):
        src,_,k,tag=identify(830)
        with paths(src):m=EventTarget(k,'full')
        with np.load(src/'chains'/(tag+'.npz')) as chain:x=chain['x'][0,0]
        v,p,_=m.decode(x);grid=m.win.grid(v[0],p[3])
        b=Block(m);l=integrated(b.stats(grid,p[-1],100.),p[-1])
        self.assertAlmostEqual(l[4],m.values(x)[0],places=5)
        for ix,pi in MIX.values():
            self.assertAlmostEqual(sum(pi),1.)
            self.assertEqual(len(ix),len(pi))

    def test_three_predictive_tails_against_joint_conditioning(self):
        from scipy.stats import chi2
        from hier_predict import Check
        from hier_events import NOISE,SCALES,FRACTIONS
        src,_,k,tag=identify(830)
        with paths(src):
            fit=EventTarget(k,'full');test=EventTarget(k,'full','test')
        c=Check(fit,test)
        with np.load(src/'chains'/(tag+'.npz')) as chain:x=chain['x'][0,0]
        h=15;noise=h//6;scale=SCALES[h%6//2];frac=FRACTIONS[h%2]
        v,phy,_=fit.decode(x);sd=phy[-1]
        g,ld=c.fit.gp.moments(fit.win.grid(v[0],phy[3]),NOISE[noise][0]*c.formal*1e6,NOISE[noise][1],1)
        _,a,G=reduce_events(g,ld,fit.win.active,sd,c.fit.q,scale,frac)
        var=sd**2*frac/(1+sd**2*frac*G);qu=var*a
        f,B,_=c.pp.fields(x);B=B*np.array([1.,scale/.05,scale/.05,scale/.05])
        # Four actual events in a common quarter. A one-bin fold makes a separate
        # dense check possible without relying on the production bin weighting.
        c.groups=c.groups[:4];c.nb=1
        kernels=[];mux=[];y=[];inner=[];oot=[];ds=[];U=[]
        for i,(e,ids,inn,oo,t,s,_) in enumerate(c.groups):
            c.groups[i]=(e,ids,inn,oo,t,s,np.ones((1,inn.sum())))
            d=f[ids];q=c.q[e]
            design=B[ids]
            kernels.append(covariance(t,s,c.formal,noise)+design@design.T+(1-frac)*sd**2*np.outer(d,d))
            Q=np.zeros((len(d),len(var)));Q[:,q]=d;U.append(Q)
            mux.extend(d*(1+qu[q]));y.extend(test.win.y[ids]);inner.extend(inn);oot.extend(oo)
            ds.append(d[inn,None])
        u=np.vstack(U);K=block_diag(*kernels)+(u*var)@u.T
        inner=np.array(inner);oot=np.array(oot)
        R=K[np.ix_(inner,oot)];O=K[np.ix_(oot,oot)]
        C=K[np.ix_(inner,inner)]-R@np.linalg.solve(O,R.T)
        r=np.array(y)-mux
        r=r[inner]-R@np.linalg.solve(O,r[oot])
        P=np.linalg.inv(C);D=block_diag(*ds)
        score=D.T@P@r
        depth=score@np.linalg.solve(D.T@P@D,score)
        expected=[chi2.sf(r@P@r,len(r)),chi2.sf(r.sum()**2/C.sum(),1),chi2.sf(depth,D.shape[1])]
        np.testing.assert_allclose(c.run(x,h),expected,rtol=1e-7,atol=1e-9)

    def test_external_score_with_measurement_error(self):
        from hier_external import scores
        from scipy.stats import norm
        rho=np.array([150.,150.])
        lp,crps,pct=scores(rho,np.array([.2,.8]),150.,30.)
        self.assertAlmostEqual(lp,norm.logpdf(150.,150.,30.))
        self.assertAlmostEqual(pct,.5)
        self.assertAlmostEqual(crps,30.*(np.sqrt(2.)-1)/np.sqrt(np.pi))

    def test_native_proposal_target(self):
        from hier_warm import FastComponent,Component
        src,_,k,tag=identify(7259)
        with paths(src):m=EventTarget(k,'full')
        with np.load(src/'chains'/(tag+'.npz')) as chain:x=chain['x'][0,0]
        for h in [1,25]:
            t=FastComponent(m,h)
            self.assertAlmostEqual(t.logp(x),Component.logp(t,x),places=5)

    def test_ou_conditional(self):
        t=np.arange(8)*.002;s=np.linspace(.002,.003,8)
        mask=np.array([False,False,True,True,True,True,False,False])
        A,D,_,_=noise_block(t,s,mask,~mask,.0012,20.)
        K=covariance(t,s,.004,2)
        X=K[np.ix_(mask,~mask)];O=K[np.ix_(~mask,~mask)]
        np.testing.assert_allclose(A@O,X,atol=1e-14)
        np.testing.assert_allclose(D+A@X.T,K[np.ix_(mask,mask)],atol=1e-14)

