"""Fit-only ensemble warm-up for proposals with weak overlap on sparse LC data."""
import ctypes
import sys
import numpy as np
from numpy.ctypeslib import ndpointer
import emcee
import stageb_sampler
from hier_refit import Component
from hier_events import OUT,identify,paths,EventTarget,calc,analyze,MIX


class FastComponent(Component):
    def __init__(self,target,h):
        super().__init__(target,h)
        self.scales=target.win.active*np.array([.05,self.scale,self.scale,self.scale])
        self.q=np.ascontiguousarray(self.b.q,np.int32)
        self.fn=ctypes.CDLL(str(OUT/'hier_component.so')).hier_component
        d=ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
        self.fn.argtypes=[ctypes.c_int,d,d,d,ndpointer(dtype=np.int32,flags='C_CONTIGUOUS'),ctypes.c_double,ctypes.c_double]
        self.fn.restype=ctypes.c_double

    def logp(self,x):
        try:
            v,p,lp=self.decode(x)
            g,ld=self.b.gp.moments(self.base.win.grid(v[0],p[3]),self.amp,self.tau,1)
            return lp+self.fn(len(self.q),g,np.ascontiguousarray(ld),self.scales,self.q,p[-1],self.f)
        except (ValueError,OverflowError,FloatingPointError):return -np.inf


def run(host,model):
    src,_,k,tag=identify(host)
    ix,_=MIX[model];h=int(ix[np.argmax(np.load(OUT/f'weights_{host}.npz')[model].sum(0))])
    label=f'{host}_{model}_h{h}'
    with paths(src):m=EventTarget(k,'full')
    target=FastComponent(m,h)
    with np.load(src/'chains'/(tag+'.npz')) as f:old=f['x'][:,::40].reshape(-1,target.dim)
    with np.load(OUT/'chains'/(label+'.npz')) as f:prev=f['x'][:,::14].reshape(-1,target.dim)
    seed=731201+host+h;rng=np.random.default_rng(seed);nw=4*target.dim
    x0=np.concatenate([prev[rng.choice(len(prev),nw//2)],old[rng.choice(len(old),nw//2)]])
    # Disperse duplicate states from the failed independence sampler without changing the target.
    x0+=rng.normal(size=x0.shape)*np.std(old,axis=0)*.02
    for x in old[::max(1,len(old)//16)]:
        np.testing.assert_allclose(target.logp(x),Component.logp(target,x),rtol=0,atol=1e-5)
    chain=emcee.EnsembleSampler(nw,target.dim,target.logp,moves=[(emcee.moves.DEMove(),.75),(emcee.moves.StretchMove(),.25)])
    chain.random_state=np.random.RandomState(seed).get_state()
    chain.run_mcmc(x0,420,skip_initial_state_check=True)
    pool=chain.get_chain(discard=170,thin=2,flat=True)
    label+='_warm'
    with paths(OUT):stageb_sampler.run(target,pool,label,seed+1,cap=16000)
    calc(host,label);analyze(host,label,model,h)
    from hier_predict import run as check
    check(host,label)

if __name__=='__main__':run(int(sys.argv[1]),sys.argv[2])

