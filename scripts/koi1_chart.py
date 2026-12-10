"""A reversible proposal chart for the high-impact transit shape. The photometric target is unchanged."""
import itertools
import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit,logit
from scipy.stats import qmc
from koi1_inputs import OUT
from koi97_models import Transit

class ShapeChart:
    def __init__(self,t,output=OUT):
        self.t=t;self.slow=[i for i,n in enumerate(t.ix) if n in (5,6,7,8)]
        self.terms=[p for deg in range(1,4) for p in itertools.combinations_with_replacement(range(len(self.slow)),deg)]
        self.qidx=None if t.linear else 5
        path=output/f'shape_{t.label}.npz'
        if path.exists():
            self.coef=np.load(path)['coef'];return
        phase=np.linspace(-.043,.043,79)
        model=Transit(t.m.fit.row,phase);model.density_bounds=(0,6)
        def flux(z):
            v,p,_=t.decode(z,False)
            return p[8]*(model.evaluate(t.m.fit.names,v)-1)
        base=np.zeros(len(t.ix));reference=flux(base)
        rows=qmc.Sobol(len(self.slow),scramble=True,seed=92743).random_base2(8) if self.slow else np.empty((1,0))
        raw=[];fits=[]
        for row in rows:
            x=base.copy()
            for j,u in zip(self.slow,row):
                x[j]=((.005+.985*u-t.center[5])/t.scale[5] if j==self.qidx else 5.6*(u-.5))
            def residual(a):
                x[:5]=a
                try:return 1e6*(flux(x)-reference)
                except ValueError:return np.full(len(phase),1e7)
            fit=least_squares(residual,base[:5],max_nfev=35,xtol=2e-7,ftol=2e-7)
            if np.isfinite(fit.cost) and np.max(abs(fit.fun))<1000:
                raw.append(x[self.slow]);fits.append(fit.x)
        design=self.basis(np.array(raw));self.coef=np.linalg.lstsq(design,fits,rcond=1e-10)[0]
        np.savez_compressed(path,coef=self.coef,anchor_inputs=raw,anchor_solutions=fits)
    def basis(self,x):
        return np.column_stack([np.ones(len(x))]+[np.prod(x[:,p],axis=1) for p in self.terms])
    def inverse(self,y):
        z=np.atleast_2d(y).copy();jac=np.zeros(len(z))
        if self.qidx is not None:
            q=expit(z[:,5]);jac=-np.logaddexp(0,-z[:,5])-np.logaddexp(0,z[:,5])-np.log(self.t.scale[5])
            z[:,5]=(q-self.t.center[5])/self.t.scale[5]
        z[:,:5]+=self.basis(z[:,self.slow])@self.coef
        return z,jac
    def forward(self,z):
        y=np.atleast_2d(z).copy()
        y[:,:5]-=self.basis(y[:,self.slow])@self.coef
        if self.qidx is not None:y[:,5]=logit(self.t.center[5]+self.t.scale[5]*y[:,5])
        return y

