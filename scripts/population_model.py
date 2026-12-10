"""Shared-star Kepler likelihood in physical log-density, using the existing batman model."""
import json
import numpy as np
import batman
from scipy.special import ndtri, ndtr
from scipy.linalg import solve_triangular
from population_data import OUT,EXPOSURE
from koi97_models import Transit
from model import scaled_axis

class HostModel:
    def __init__(self,kic,mode,side='fit',fine=False):
        self.cfg=json.loads((OUT/'config'/f'{kic}.json').read_text())
        self.mode=mode
        self.ecc=mode!='circular'
        self.image=self.cfg['rcf'] is not None and mode!='unit'
        self.planets=self.cfg['planets']
        self.n=len(self.planets)
        self.stride=5 if self.ecc else 3
        self.dim=3+self.n*self.stride+int(self.image)
        self.start=np.zeros(self.dim)
        self.start[1:3]=ndtri([.35,.4])
        self.parts=[]
        self.names=['logrho_app','b','ror','q1','q2','z_h','z_k','offset_sec']
        self.audit=self.cfg['host'] in (196,1) and mode in ('source','unit')
        if self.audit:
            if self.cfg['host']==196:
                from koi196_orbit import Factors
                self.rv=Factors('O3')
            else:
                from koi1_orbit import RVGrid
                self.rv=RVGrid()
        for i,p in enumerate(self.planets):
            with np.load(OUT/'observations'/(p['koi']+'.npz')) as d:
                order=12 if fine else 6
                times=d[f'{side}_t{order}']; weights=d[f'{side}_w{order}']
                y=d[side+'_y'];cov=d[side+'_cov']
            row=dict(p)
            for key in ('ECOSW','ESINW'):
                row[key]=0.;row[key+'_EUP']=row[key+'_ELO']=1.
            transit=Transit(row,times.ravel())
            transit.density_bounds=(0,6)
            sub={'LC':15,'SC':5}[p['cadence']]
            if fine:sub=2*sub+1
            transit.model=batman.TransitModel(transit.p,times.ravel(),supersample_factor=sub,
                exp_time=EXPOSURE[p['cadence']]/86400*(1-1/sub))
            L=np.linalg.cholesky(cov)
            self.parts.append((transit,weights,y,solve_triangular(L,np.eye(len(y)),lower=True)))
            j=3+self.stride*i
            self.start[j+1]=np.log(np.clip(p['NEA_ROR'],.005,.35))
        p=self.planets[0];dur=p['NEA_DURATION_HR']/24
        self.start[0]=3*np.log10(p['NEA_PERIOD']/(np.pi*dur)/scaled_axis(0,p['NEA_PERIOD']))
        self.nobs=sum(len(c[2]) for c in self.parts)

    def orbit(self,p,z):
        if not self.ecc:return 0.,0.
        if self.audit or self.mode=='weak':return tuple(.1*z)
        if p['group']=='tidal':
            return tuple(z*(p['ECC_PRIOR_PARAM']*np.linalg.norm(z)/2))
        if p['group']=='multiplanet':return tuple(p['ECC_PRIOR_PARAM']*z)
        return tuple(p[key]+float(v)*abs(p[key+('_EUP' if v>=0 else '_ELO')]) for key,v in zip(('ECOSW','ESINW'),z))

    def decode(self,x):
        q=ndtr(x[1:3])
        if np.any(abs(x[1:3])>8):raise ValueError('limb support')
        normal=[*x[1:3]]
        fraction=1.
        if self.image:
            rcf=self.cfg['rcf']+self.cfg['rcf_sd']*x[-1]
            if rcf<1:raise ValueError('imaging support')
            fraction=rcf**-2;normal.append(x[-1])
        values=[];physical=[];logr_sum=0.;factor=0.
        for i,p in enumerate(self.planets):
            j=3+i*self.stride
            zb,lr,offset=x[j:j+3]
            if abs(zb)>8 or not -12<lr<0:raise ValueError('chord')
            normal.append(zb);logr_sum+=lr
            r=np.exp(lr);chord=ndtr(zb);b=(1+r)*chord
            z=x[j+3:j+5] if self.ecc else []
            normal.extend(z);h,k=self.orbit(p,z);e2=h*h+k*k
            if e2>=1:raise ValueError('orbit')
            g=(1+k)/np.sqrt(1-e2)
            if i==0:
                logrho=x[0]+1.5*np.log10((1+r)**2*(1-chord**2))-3*np.log10(g)
                if not 0<logrho<6:raise ValueError('density')
            a=scaled_axis(logrho,p['NEA_PERIOD'])
            ci=b*(1+k)/(a*(1-e2))
            if ci>=1 or a*(1-np.sqrt(e2))<=1+r:raise ValueError('geometry')
            dur=p['NEA_DURATION_HR']*3600
            epoch=offset*dur+p['NEA_PERIOD']*86400/(2*np.pi)*h/g**3*ci**2/(1-ci**2)
            if abs(epoch)>dur/2:raise ValueError('epoch support')
            if self.audit:
                factor+=self.rv(h,k)
                if self.cfg['host']==196:
                    from koi196_orbit import phase_shift
                    if b*(1+k)/(1-k)>=1+r:raise ValueError('no detected occultation')
                    u=phase_shift(h,k)+epoch/(86400*p['NEA_PERIOD'])+.001
                    factor-=.5*(u/(.004 if u>=0 else .011))**2
                else:
                    from koi1_orbit import eclipse
                    factor+=eclipse(h,k)
            values.append([logrho+3*np.log10(g),b,r,*q,h,k,epoch])
            physical.extend([b,r,h,k,epoch])
        prior=logr_sum-.5*np.dot(normal,normal)+factor
        return values,np.array([10**logrho,*q,fraction,*physical]),prior

    def residual(self,x):
        v,physical,lp=self.decode(x)
        parts=[]
        for u,(transit,w,y,inv) in zip(v,self.parts):
            flux=transit.evaluate(self.names,u).reshape(w.shape)
            pred=1+physical[3]*(w*(flux-1)).sum(1)
            parts.append(inv@(pred-y))
        return np.concatenate(parts),physical,lp

    def logp(self,x):
        try:
            res,_,lp=self.residual(x)
            v=lp-.5*(res@res)
            return v if np.isfinite(v) else -np.inf
        except (ValueError,OverflowError,FloatingPointError):return -np.inf

