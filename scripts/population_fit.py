"""Frozen data-informed proposals followed by four independent exact-target MH chains."""
import json
import sys
import time
import numpy as np
import emcee
from scipy.optimize import least_squares
from scipy.special import ndtri
from koi97_ablate import diagnostics
from koi97_bench_transport import Triangular
from koi97_bench_refine import mixture
from koi98_window_mcmc import FixedProposal
from population_data import OUT
from population_model import HostModel

class Chart(Triangular):
    def __init__(self,pool,model):
        self.order=[j for j in range(model.dim) if j not in (0,3,4)]+[3,4,0]
        super().__init__(pool)

    def basis(self,a):
        # Quadratic conditional centers/scales keep joint two-planet proposals inexpensive.
        if a.shape[1]==0:return np.ones((len(a),1))
        u=np.clip(a,-5,5);i,j=np.triu_indices(u.shape[1])
        return np.column_stack([np.ones(len(a)),u,u[:,i]*u[:,j]])

def pilot(m,rng,seed):
    starts=[]
    for frac in (.15,.65,.90,.985):
        x=m.start.copy()
        for j in range(3,3+m.n*m.stride,m.stride):x[j]=ndtri(frac)
        if m.image:x[-1]=.4
        def residual(x):
            try:
                r,p,lp=m.residual(x)
                # Auxiliary regularization affects only optimization/proposal design.
                return np.r_[r,(x-m.start)*.45]
            except (ValueError,OverflowError,FloatingPointError):return np.full(m.nobs+m.dim,1e6)
        fit=least_squares(residual,x,x_scale='jac',max_nfev=220)
        lp=m.logp(fit.x)
        if np.isfinite(lp):starts.append((lp,fit.x,fit.jac))
    starts.sort(key=lambda v:-v[0])
    if not starts:raise ValueError('all initial geometry fits invalid')
    good=[v for v in starts if v[0]>=starts[0][0]-35]
    pos=[];attempt=0
    while len(pos)<2*m.dim+12 and attempt<5000:
        _,x,J=good[attempt%len(good)];attempt+=1
        cov=np.linalg.inv(J.T@J+np.eye(m.dim)*.05)
        y=x+np.linalg.cholesky(cov)@rng.normal(size=m.dim)*.35
        if np.isfinite(m.logp(y)):pos.append(y)
    if len(pos)<2*m.dim+12:raise ValueError('insufficient finite pilot starts')
    sampler=emcee.EnsembleSampler(len(pos),m.dim,m.logp,moves=[(emcee.moves.DEMove(),.7),(emcee.moves.StretchMove(),.3)])
    sampler.random_state=np.random.RandomState(seed).get_state()
    sampler.run_mcmc(pos,330,skip_initial_state_check=True)
    return sampler.get_chain(discard=120,thin=2,flat=True),[v[0] for v in starts]

def sample(kic,mode,refine=False):
    path=OUT/'chains'/f'{kic}_{mode}'
    parent=path
    if refine:
        if json.loads(parent.with_suffix('.json').read_text())['passed']:return
        path=OUT/'refined'/parent.name
        path.parent.mkdir(exist_ok=True)
    if path.with_suffix('.json').exists() and path.with_suffix('.npz').exists():return
    m=HostModel(kic,mode)
    tic=time.perf_counter();seed=99187+kic+sum(ord(s) for s in mode)
    seed+=10000019*int(refine)
    rng=np.random.default_rng(seed)
    if refine:
        with np.load(parent.with_suffix('.npz')) as old:
            prior=old['x'][:,::11]
        pool=prior.reshape(-1,m.dim)
        starts=json.loads(parent.with_suffix('.json').read_text())['initial_logp']
    else:pool,starts=pilot(m,rng,seed)
    chart=Chart(pool,m);zp,_=chart.transform(pool)
    proposal=FixedProposal(*mixture(zp,seed))
    state=pool[np.argsort(pool[:,0])[(len(pool)*np.array([.1,.35,.65,.9])).astype(int)]].copy()
    logp=np.array([m.logp(v) for v in state])
    def logq(x):
        z,jac=chart.transform(x)
        return proposal.logpdf(z)+jac
    current_q=logq(state)
    history=[];accepts=[];elapsed=0
    stops=(4000,10000,20000,36000) if refine else (2000,5000,12000)
    for stop in stops:
        n=stop-elapsed
        z=proposal.sample(4*n,rng)
        candidates=chart.transform(z,inverse=True)
        q=logq(candidates).reshape(n,4)
        candidates=candidates.reshape(n,4,-1)
        logu=np.log(rng.random((n,4)))
        # One third of moves use a fixed symmetric difference-of-pilot-draws kernel.
        delta=pool[rng.integers(len(pool),size=(n,4))]-pool[rng.integers(len(pool),size=(n,4))]
        delta*=rng.choice([.15,.35,.65],size=(n,4,1))
        for t in range(n):
            local=t%3==1
            y=state+delta[t] if local else candidates[t]
            score=np.array([m.logp(v) for v in y])
            ratio=score-logp+(0 if local else current_q-q[t])
            take=logu[t]<ratio
            if take.any():
                state[take]=y[take];logp[take]=score[take]
                current_q[take]=logq(y[take]) if local else q[t,take]
            history.append(state.copy());accepts.append(take)
        elapsed=stop
        chain=np.stack(history[800::3] if refine else history[400:],axis=1)
        physical=np.array([[m.decode(v)[1] for v in c] for c in chain])
        check=[chain,physical[:,:,np.ptp(physical,axis=(0,1))>1.e-12]]
        for i in range(m.n):
            grazing=physical[:,:,4+5*i]+physical[:,:,5+5*i]>1
            if grazing.any() and not grazing.all():check.append(grazing[:,:,None].astype(float))
        r,ess=diagnostics(np.concatenate(check,axis=2))
        passed=bool(np.isfinite(r).all() and np.isfinite(ess).all() and max(r)<=1.01 and min(ess)>=400)
        info=dict(kic=kic,mode=mode,passed=passed,rhat=float(np.nanmax(r)),ess=float(np.nanmin(ess)),seed=seed,
                  steps=stop,burn=400,accept=np.mean(accepts,axis=0).tolist(),initial_logp=starts,
                  seconds=time.perf_counter()-tic,chain_rho=np.median(physical[:,:,0],axis=1).tolist())
        info.update(refined=refine,burn=800 if refine else 400,thin=3 if refine else 1)
        if passed or stop==stops[-1]:
            np.savez_compressed(path.with_suffix('.npz'),x=chain,physical=physical)
            path.with_suffix('.json').write_text(json.dumps(info,indent=2))
            print(kic,mode,info['rhat'],info['ess'],passed,flush=True);break

if __name__=='__main__':
    sample(int(sys.argv[1]),sys.argv[2],'--refine' in sys.argv)

