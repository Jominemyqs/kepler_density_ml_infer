"""Pilot-adapted mixture proposals with independent fixed-kernel Metropolis production."""
import json
import time
import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.special import logsumexp
from population_fit import Chart
from population_data import OUT as PILOT
from koi97_ablate import diagnostics,Proposal
from koi98_window_mcmc import FixedProposal

OUT=PILOT.parent/'population_final'
class MixtureChart:
    def __init__(self,pool,m,seed):
        self.chart=Chart(pool,m)
        z,_=self.chart.transform(pool)
        cov=np.cov(z.T)+np.eye(m.dim)*1e-6
        center=z.mean(0); L=np.linalg.cholesky(cov)
        u=np.linalg.solve(L,(z-center).T).T
        _,idx=kmeans2(u,12,minit='++',seed=seed,iter=15)
        resp=np.eye(12)[idx]
        for _ in range(8):
            counts=resp.sum(0)
            parts=[];weights=[];logs=[]
            for j,count in enumerate(counts):
                if count<2*m.dim:continue
                w=resp[:,j]/count;mean=w@u;v=u-mean
                C=(v*w[:,None]).T@v+.003*np.eye(m.dim)
                part=Proposal(mean,C,9);parts.append(part);weights.append(count/len(u))
                logs.append(np.log(weights[-1])+part.logpdf(u))
            log=np.column_stack(logs);resp=np.exp(log-logsumexp(log,axis=1)[:,None])
        self.center=center;self.L=L;self.ld=np.log(np.diag(L)).sum()
        self.dist=FixedProposal([*parts,Proposal(np.zeros(m.dim),np.eye(m.dim)*1.5,4)],[*(np.array(weights)*.92),.08])
    def draw(self,n,rng):
        u=self.dist.sample(n,rng)
        return self.chart.transform(self.center+u@self.L.T,inverse=True)
    def logq(self,x):
        z,j=self.chart.transform(x);u=np.linalg.solve(self.L,(z-self.center).T).T
        return self.dist.logpdf(u)-self.ld+j

def run(m,pool,tag,seed,cap=24000):
    base=OUT/'chains'/tag
    if base.with_suffix('.json').exists():return
    tic=time.perf_counter();rng=np.random.default_rng(seed)
    orig=pool[rng.choice(len(pool),min(5000,len(pool)),replace=False)]
    trial=orig.copy(); stages=[]
    for it in range(4):
        proposal=MixtureChart(trial,m,seed+it)
        if it==3:break
        y=proposal.draw(4096,rng)
        lr=np.array([m.logp(v) for v in y])-proposal.logq(y)
        good=np.isfinite(lr)
        if good.sum()<40:raise ValueError(f'{tag}: insufficient valid proposals')
        # Truncate training weights only. Retain diverse initial samples in the proposal.
        a=np.minimum(lr[good],np.quantile(lr[good],.98))
        wt=np.exp(a-logsumexp(a));draw=y[good][rng.choice(len(a),4000,p=wt)]
        trial=np.vstack([orig[rng.choice(len(orig),700)],draw])
        stages.append(dict(valid=int(good.sum()),weight_ess=float(np.exp(2*logsumexp(lr)-logsumexp(2*lr)))))
    ok=np.array([np.isfinite(m.logp(v)) for v in orig])
    valid=orig[ok];idx=np.argsort(valid[:,3])
    state=valid[idx[(np.array([.03,.32,.68,.97])*len(idx)).astype(int)]].copy()
    current=np.array([m.logp(v) for v in state])-proposal.logq(state)
    hist=[];accepted=0;checkpoints=[]
    for step in range(0,cap,1000):
        y=proposal.draw(4000,rng);lq=proposal.logq(y)
        lpi=np.array([m.logp(v) for v in y]);ratio=lpi-lq
        for cand,lr,lu in zip(y.reshape(1000,4,-1),ratio.reshape(-1,4),np.log(rng.random((1000,4)))):
            take=lu<lr-current;state[take]=cand[take];current[take]=lr[take];accepted+=take.sum()
            hist.append(state.copy())
        n=step+1000
        if n not in (3000,8000,16000,cap):continue
        x=np.stack(hist[500::2],axis=1)
        phy=np.array([[m.decode(v)[1] for v in c] for c in x])
        checks=[x,phy[:,:,np.ptp(phy,axis=(0,1))>1e-12]]
        for i in range(m.n):
            branch=phy[:,:,4+5*i]+phy[:,:,5+5*i]>1
            if branch.any() and not branch.all():checks.append(branch[:,:,None].astype(float))
        R,E=diagnostics(np.concatenate(checks,axis=2))
        passed=bool(np.all(R<=1.01) and np.all(E>=400))
        checkpoints.append([n,float(np.max(R)),float(np.min(E))])
        if passed or n==cap:break
    np.savez_compressed(base.with_suffix('.npz'),x=x,physical=phy)
    info=dict(tag=tag,seed=seed,passed=passed,steps=n,rhat=float(max(R)),ess=float(min(E)),accept=float(accepted/(4*n)),
        chain_rho=np.median(phy[:,:,0],axis=1).tolist(),seconds=time.perf_counter()-tic,adapt=stages,history=checkpoints)
    base.with_suffix('.json').write_text(json.dumps(info,indent=2))
    print(tag,info['rhat'],info['ess'],flush=True)

