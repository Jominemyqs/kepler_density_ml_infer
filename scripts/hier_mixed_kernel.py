"""Use a symmetric local move alongside a fixed global proposal on the final difficult fit."""
import json
import time
import numpy as np
from hier_events import OUT,identify,paths,EventTarget,calc,analyze
from hier_warm import FastComponent
from koi97_ablate import diagnostics
from stageb_sampler import MixtureChart
from hier_predict import run as ppc


def run():
    host=7259;h=25;label='7259_M2_h25_warm_mixed'
    src,_,k,_=identify(host)
    with paths(src):m=EventTarget(k,'full')
    target=FastComponent(m,h)
    path=OUT/'chains'/label
    if not path.with_suffix('.json').exists():
        rng=np.random.default_rng(8307259);tic=time.perf_counter()
        f=np.load(OUT/'chains/7259_M2_h25_warm.npz')
        x=f['x'][:,::3].reshape(-1,m.dim);ids=rng.choice(len(x),min(len(x),6500),replace=False)
        proposal=MixtureChart(x[ids],m,8307259)
        jitter=np.linalg.cholesky(np.cov(x.T))
        # Use four separated geometry starts and a fixed kernel throughout production.
        states=x[np.argsort(x[:,3])[(len(x)*np.array([.03,.3,.7,.97])).astype(int)]].copy()
        lp=np.array([target.logp(row) for row in states]);lq=proposal.logq(states)
        hist=[];total=0;acc_local=0;history=[]
        for batch in range(32):
            # Three global steps followed by one local Metropolis update, repeated.
            candidates=proposal.draw(750*4,rng)
            logs=proposal.logq(candidates).reshape(750,4)
            post=np.array([target.logp(row) for row in candidates]).reshape(750,4)
            candidates=candidates.reshape(750,4,-1)
            j=0
            for i in range(1000):
                local=i%4==3
                if local:
                    new=states+(rng.normal(size=states.shape)@jitter.T)*rng.choice([.12,.35,.65])
                    newlp=np.array([target.logp(row) for row in new])
                    delta=newlp-lp
                else:
                    new=candidates[j];newlp=post[j];newq=logs[j];j+=1
                    delta=(newlp-newq)-(lp-lq)
                ok=np.log(rng.uniform(size=4))<delta
                states[ok]=new[ok];lp[ok]=newlp[ok]
                if local and ok.any():lq[ok]=proposal.logq(new[ok])
                if not local:lq[ok]=newq[ok]
                total+=ok.sum();acc_local+=ok.sum()*local
                hist.append(states.copy())
            n=(batch+1)*1000
            if n not in [3000,8000,16000,32000]:continue
            chains=np.stack(hist[500::2],axis=1)
            physical=np.array([[m.decode(v)[1] for v in c] for c in chains])
            checks=[chains,physical[:,:,np.ptp(physical,axis=(0,1))>1e-12]]
            branch=physical[:,:,4]+physical[:,:,5]>1
            if branch.any() and not branch.all():checks.append(branch[:,:,None].astype(float))
            R,E=diagnostics(np.concatenate(checks,axis=2));passed=bool(np.all(R<=1.01) and np.all(E>=400))
            history.append([n,float(max(R)),float(min(E))])
            if passed:break
        np.savez_compressed(path.with_suffix('.npz'),x=chains,physical=physical)
        path.with_suffix('.json').write_text(json.dumps(dict(tag=label,seed=8307259,passed=passed,steps=n,
            rhat=float(max(R)),ess=float(min(E)),accept=total/(n*4),local_accept=acc_local/n,
            seconds=time.perf_counter()-tic,history=history),indent=2))
    calc(host,label);analyze(host,label,'M2',h);ppc(host,label)

if __name__=='__main__':run()

