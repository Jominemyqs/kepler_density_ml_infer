"""Target-specific exact Metropolis inference for the declared folded-light-curve likelihood."""
import json
import sys
from time import perf_counter

import emcee
import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import least_squares
from scipy.special import ndtr, ndtri, logsumexp
from koi97_ablate import diagnostics
from koi97_bench_refine import mixture
from koi97_bench_transport import Triangular
from koi97_models import Transit
from model import scaled_axis
from stellar_observations import OUT, MODES

class Fit:
    def __init__(self,i,mode,side='fit',order=4,data_dir=OUT):
        self.i,self.mode=i,mode
        self.row=r=json.loads((data_dir/f'physics_{i}.json').read_text())
        self.d=d=dict(np.load(data_dir/f'observation_{i}.npz'))
        self.eclipse='eclipse' in mode
        self.free='fixed' not in mode
        self.names=['logrho_app','b','ror','q1','q2']
        if self.eclipse:self.names+=['z_h','z_k']
        self.names+=['offset_sec']
        self.imaging=mode=='imaging_eclipse'
        if self.imaging:
            import csv
            with (data_dir/'imaging_companions.csv').open() as stream:
                companion=next(v for v in csv.DictReader(stream) if int(v['koi'])==i)
            self.rcf=float(companion['rcf']),float(companion['sigma_rcf'])
        self.dim=4+2*self.free+2*self.eclipse+int(self.imaging or (mode=='blend_eclipse' and i!=5))
        self.prob=d[f'{side}_p{order}']; self.y=d[side+'_y']
        self.transit=Transit(r,d[f'{side}_t{order}'].ravel())
        self.transit.density_bounds=(0,6)
        self.cov=d[side+('_white' if mode.startswith('white') else '_event')]
        self.L=np.linalg.cholesky(self.cov); self.inv=solve_triangular(self.L,np.eye(len(self.y)),lower=True)
        u,v=r['ld'];self.q0=((u+v)**2,u/(2*(u+v)))
    def unpack(self,x):
        # x1 is a probit fraction of the entire transit chord, including grazing.
        A,z,lr,t=x[:4]
        if not (-12<lr<0 and abs(z)<8.1 and abs(A)<12): raise ValueError('chart')
        rr=np.exp(lr); frac=ndtr(z); b=(1+rr)*frac
        app=A+1.5*np.log10((1+rr)**2*(1-frac**2))
        q=ndtr(x[4:6]) if self.free else self.q0
        if not (0<q[0]<1 and 0<q[1]<1): raise ValueError('limb')
        at=4+2*self.free
        extra=x[at:at+2] if self.eclipse else []
        h=k=0.
        if self.eclipse:
            zh,zk=extra
            r=self.row
            h=r['ECOSW']+zh*abs(r['ECOSW_EUP' if zh>=0 else 'ECOSW_ELO'])
            k=r['ESINW']+zk*abs(r['ESINW_EUP' if zk>=0 else 'ESINW_ELO'])
        e2=h*h+k*k
        if e2>=1:raise ValueError('ecc')
        rho=app-3*np.log10((1+k)/np.sqrt(1-e2))
        if not 0<rho<6:raise ValueError('density')
        a=scaled_axis(rho,self.row['NEA_PERIOD'])
        ci=b*(1+k)/(a*(1-e2))
        if ci>=1 or a*(1-np.sqrt(e2))<=1+rr: raise ValueError('geometry')
        dt=-self.row['NEA_PERIOD']*86400/(2*np.pi)*(1-e2)**1.5/(1+k)**3*h*ci**2/(1-ci**2)
        epoch=t-dt
        if abs(epoch)>=self.d['duration']*86400/2:raise ValueError('epoch')
        fraction=1.
        if self.mode=='blend_eclipse':
            if self.i==98:fraction=1/(1+10**(-.4*(.44+.10*x[-1])))
            elif self.i==1:fraction=1-(.0258+.0008*x[-1])
            elif self.i==5:fraction=.75
            if not 0<fraction<=1:raise ValueError('dilution')
        if self.imaging:
            rc=self.rcf[0]+self.rcf[1]*x[-1]
            if rc<1:raise ValueError('dilution')
            fraction=rc**-2
        v=np.array([app,b,rr,*q,*extra,epoch])
        physical=np.array([10**rho,b,rr,*q,h,k,epoch,fraction])
        prior=lr-.5*(z*z+x[4:]@x[4:]) # flat r, log-density and epoch, flat chord fraction and q
        return v,physical,prior
    def evaluate(self,x):
        v,p,prior=self.unpack(x)
        f=self.transit.evaluate(self.names,v).reshape(self.prob.shape)
        m=1+p[-1]*np.sum((f-1)*self.prob,axis=1)
        return m,p,prior
    def logp(self,x):
        try:
            m,_,prior=self.evaluate(x)
        except (ValueError,OverflowError,FloatingPointError):return -np.inf
        z=self.inv@(self.y-m)
        return prior-.5*(z@z)
    def pilots(self,rng):
        centers=[]
        init_r=np.clip(self.row['NEA_ROR'],.015,.18)
        for frac,r in [(.12,init_r),(.65,init_r),(.85,init_r),(.975,init_r*1.6),(.99,.35),(.997,.75)]:
            x=np.array([3.,ndtri(frac),np.log(r),0.,*([ndtri(self.q0[0]),ndtri(self.q0[1])] if self.free else []),*([0.,0.] if self.eclipse else []),*([0.] if self.dim>4+2*self.free+2*self.eclipse else [])])
            # T14 fixes a good initial chord-scaled apparent density.
            x[0]=np.log10((self.row['NEA_PERIOD']/(np.pi*self.d['duration']))**3/scaled_axis(0,self.row['NEA_PERIOD'])**3)
            def residual(v):
                try: m,_,_=self.evaluate(v)
                except ValueError:return np.full(len(self.y)+self.dim-3,1e6)
                return np.r_[self.inv@(m-self.y),v[1],v[4:]]
            res=least_squares(residual,x,x_scale='jac',max_nfev=250)
            if np.isfinite(self.logp(res.x)):centers.append((self.logp(res.x),res.x,res.jac))
        centers.sort(key=lambda a:-a[0])
        viable=[v for v in centers if v[0]>centers[0][0]-25]
        pos=[]
        while len(pos)<40:
            _,x,J=viable[len(pos)%len(viable)]
            scale=np.r_[.3,1,.3,120.,np.ones(self.dim-4)]
            cov=np.linalg.inv((J*scale).T@(J*scale)+np.eye(self.dim)*.1)
            v=x+scale*(np.linalg.cholesky(cov)@rng.normal(size=self.dim))*.45
            if np.isfinite(self.logp(v)):pos.append(v)
        return np.array(pos),[float(c[0]) for c in centers]

class Transport(Triangular):
    def __init__(self,v):
        # Marginalize weak eclipse/limb coordinates first; transit depth and duration last.
        self.order=[*range(v.shape[1]-1,3,-1),1,2,0,3]
        super().__init__(v)

def sample(m, draws, seed):
    rng=np.random.default_rng(seed)
    start=perf_counter()
    pos,starts=m.pilots(rng)
    pilot=emcee.EnsembleSampler(len(pos),m.dim,m.logp,moves=[(emcee.moves.DEMove(),.75),(emcee.moves.StretchMove(),.25)])
    pilot.random_state=np.random.RandomState(seed).get_state()
    pilot.run_mcmc(pos,950,skip_initial_state_check=True)
    base=pilot.get_chain(discard=400,thin=3,flat=True)
    tr=Transport(base)
    z,_=tr.transform(base)
    for j,n in enumerate([2400,4*(draws+1)]):
        comps,weight=mixture(z,seed+j)
        ids=rng.choice(len(weight),n,p=weight)
        u=np.empty((n,m.dim))
        for k,c in enumerate(comps):
            if (ids==k).any():u[ids==k]=c.rvs((ids==k).sum(),rng)
        v=tr.transform(u,inverse=True)
        logq=logsumexp([np.log(a)+b.logpdf(u) for a,b in zip(weight,comps)],axis=0)+tr.transform(v)[1]
        score=np.array([m.logp(x) for x in v])-logq
        if j==0:
            z=np.r_[z[::2],u[rng.choice(n,3600,p=np.exp(score-logsumexp(score)))]]
    chains=[];accept=[]
    for g,rat in zip(v.reshape(4,-1,m.dim),score.reshape(4,-1)):
        ok=np.flatnonzero(np.isfinite(rat))
        # Independent initial finite state. Begin sampling at its index instead of looking ahead.
        idx=ok[0]; ids=[idx]*idx
        for t in range(idx+1,len(g)):
            if np.log(rng.random())<rat[t]-rat[idx]:idx=t
            ids.append(idx)
        ids=ids[draws//4:]
        chains.append(g[ids]);accept.append(len(np.unique(ids))/len(ids))
    x=np.array(chains)
    p=np.array([m.unpack(v)[1] for v in x.reshape(-1,m.dim)]).reshape(4,-1,9)
    active=[0,1,2,7]+([3,4] if m.free else [])+([5,6] if m.eclipse else [])+([8] if m.imaging or (m.mode=='blend_eclipse' and m.i!=5) else [])
    R,E=diagnostics(p[:,:,active])
    # Include sampled coordinates and joint grazing membership whenever visited on both sides.
    rx,ex=diagnostics(x);rmax=float(max(R.max(),rx.max()));emin=float(min(E.min(),ex.min()))
    g=p[:,:,1]+p[:,:,2]>1
    if 0<g.sum()<g.size and all(0<f.sum()<len(f) for f in g):
        rg,eg=diagnostics(g.astype(float)[:,:,None]);rmax=max(rmax,float(rg[0]));emin=min(emin,float(eg[0]))
    return x,p,dict(max_rhat=rmax,min_ess=emin,rho_ess=E[0],accept=accept,seed=seed,draws=draws,starts=starts,grazing_per_chain=g.mean(1).tolist(),elapsed=perf_counter()-start,passed=rmax<=1.01 and emin>=400)

def fit(i,mode):
    lab=f'{i}_{mode}'
    if (OUT/f'run_{lab}.json').exists():return
    m=Fit(i,mode); diag=[]
    for steps in (1800,6500,18000):
        path=OUT/f'{lab}_{steps}.json'
        if path.exists():info=json.loads(path.read_text())
        else:
            x,p,info=sample(m,steps,122300+i*71+steps+sum(map(ord,mode)))
            np.savez_compressed(OUT/f'{lab}_{steps}.npz',x=x,physical=p)
            path.write_text(json.dumps(info,indent=2))
        diag.append(info);print(lab,steps,info['max_rhat'],info['min_ess'],flush=True)
        if info['passed']:break
    (OUT/f'run_{lab}.json').write_text(json.dumps(diag,indent=2))

if __name__=='__main__':
    i=int(sys.argv[1]);modes=sys.argv[2:] or [*MODES, *(['blend_eclipse'] if i in (1,5,98) else [])]
    for mode in modes:fit(i,mode)
