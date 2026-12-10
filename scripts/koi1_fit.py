"""Full-window matched orbital scenarios with independent, exact MH correction."""
import numpy as np
from scipy.special import ndtri
from koi1_inputs import OUT
from koi1_orbit import RVGrid,eclipse
from koi98_window import Window

class Model:
    def __init__(self,label,step=18):
        self.label=label;self.orbit=label[:2];self.linear='linear' in label
        self.blend='unit' not in label;self.ecc=self.orbit!='O0'
        self.m=m=Window(1,step=step,data_path=OUT/'data_1.npz')
        self.mask=m.data['quarter']<np.unique(m.data['quarter'])[-5]
        self.rv=RVGrid() if self.orbit in ('O3','O4') else None
        self.ix=np.array([0,1,2,3,4]+([] if self.linear else [5])+([6,7] if self.ecc else [])+
                         ([8] if self.blend else [])+[9])
        # Native fit code maps standardized eclipse coordinates to the two measured components.
        # Other scenarios use physical h,k directly in the exact same transit routine.
        if self.orbit!='O1':
            for key in ('ECOSW','ESINW'):
                for suffix in ('','_EUP','_ELO'):
                    m.fit.row[key+suffix]=0. if suffix=='' else 1.
            m.transit.row=m.fit.row
        self.center=np.array([3.5,ndtri(.844/1.125),np.log(.125),0.,.39,.13,0.,0.,0.,-5.5])
        self.center[0]=3.18-1.5*np.log10(1.125**2-.844**2)
        self.scale=np.array([.001,.005,.003,1.,.018,.09,1.,1.,1.,.40])
        if self.linear:self.center[4]=.55
        if self.orbit in ('O2','O3','O4','O5'):
            self.scale[6:8]={'O2':(.001,.1),'O3':(.012,.025),'O4':(.001,.025),'O5':(.1,.1)}[self.orbit]
        self.norm=m.norm
    def decode(self,z,factors=True):
        x=self.center.copy();x[self.ix]+=self.scale[self.ix]*z
        q=x[4:6].copy()
        if self.linear:q=np.array([q[0]**2,.5]) if x[4]>0 else np.zeros(2)
        if np.any(q<=0) or np.any(q>=1) or not -8<x[-1]<-2:raise ValueError('prior')
        x[4:6]=ndtri(q)
        v,p,prior=self.m.fit.unpack(x[:-1])
        prior+=.5*(x[4:6]@x[4:6]) # uniform q or uniform linear coefficient
        if self.orbit!='O1':
            prior+=.5*(x[6:8]@x[6:8]) # replace archive standardized component factor
            prior-=.5*((p[5]/.1)**2+(p[6]/.1)**2)
        if factors and self.orbit in ('O2','O4'):prior+=eclipse(p[5],p[6])
        if factors and self.rv:prior+=self.rv(p[5],p[6])
        if not self.blend:p[8]=1.
        return v,np.r_[p,np.exp(x[-1])],prior
    def score(self,z):
        try:
            v,p,prior=self.decode(z)
            terms=self.m.terms(self.m.grid(v,p[8]));ll=self.m.likelihood(terms,p[9])
            return np.r_[ll[self.mask].sum()+prior,ll[~self.mask].sum(),p]
        except (ValueError,OverflowError,FloatingPointError):
            return np.r_[-np.inf,0.,np.zeros(10)]
