"""Independent four-chain check of the OU full-window target with free scale."""
import argparse
import json
from time import perf_counter
import numpy as np
from koi98_scale import OUT,GP,Target,LIMIT,normalized
from koi98_gp_image import FastChart
from koi98_gp_fit import FixedProposal,mixture,diagnostics,imaging_logratio

def run(imaging=False):
    tic=perf_counter();seed=183242+int(imaging);rng=np.random.default_rng(seed)
    label='direct_ou_image' if imaging else 'direct_ou'
    t=Target('98_all');m=t.model;gp=GP(t.tag,target=t);sigma=gp.args[2].copy()
    f=np.load(OUT/('98_all_N1_image_shift.npz' if imaging else '98_all_N1_shift.npz'))
    physical=f['physical'].reshape(-1,13)
    x=f['x'].reshape(-1,f['x'].shape[-1])[:,:-2]
    pool=np.column_stack([x,np.log(physical[:,10:13])])
    w=normalized(f['logweight'].ravel());pilot=pool[rng.choice(len(w),3200,p=w)]
    chart=FastChart(pilot[:,:-3]);zp,_=chart.chart.transform(pilot[:,:-3])
    hc=pilot[:,-3:].mean(0);L=np.linalg.cholesky(np.cov(pilot[:,-3:].T))
    z=np.c_[zp,np.linalg.solve(L,(pilot[:,-3:]-hc).T).T]
    prop=FixedProposal(*mixture(z,seed));cur=z[np.argsort(pilot[:,-1])[(np.array([.06,.35,.65,.94])*len(z)).astype(int)]].copy()
    def evaluate(z):
        x,jac=chart.inverse(z[:,:-3]);h=hc+z[:,-3:]@L.T
        lp=np.full(len(x),-np.inf);phys=np.zeros((len(x),13))
        for j,(row,hj) in enumerate(zip(x,h)):
            a,tau,s=np.exp(hj)
            if not (1<a<250 and .5<tau<30 and LIMIT[0]<hj[-1]<LIMIT[1]):continue
            try:
                v,p,prior=t.decode(row)
                if imaging:prior+=imaging_logratio(p)
                gp.args[2]=np.ascontiguousarray(s*sigma)
                lp[j]=gp.logs(m.grid(v,p[8]),p[9],a,tau,1).sum()+prior-jac[j]
                phys[j]=np.r_[p,a,tau,s]
            except (ValueError,OverflowError,FloatingPointError):continue
        return lp,phys
    lp,pc=evaluate(cur);history=[];latent=[];accepted=np.zeros(2)
    for step in range(1,16001):
        if step%2:
            proposal=prop.sample(4,rng);ratio=prop.logpdf(cur)-prop.logpdf(proposal)
        else:
            diff=z[rng.integers(len(z),size=4)]-z[rng.integers(len(z),size=4)]
            proposal=cur+diff*rng.choice([.18,.35,.65],size=(4,1));ratio=0
        ln,pp=evaluate(proposal);take=np.log(rng.random(4))<ln-lp+ratio
        lp[take]=ln[take];cur[take]=proposal[take];pc[take]=pp[take];accepted[step%2]+=sum(take)
        if step>400:history.append(pc.copy());latent.append(cur.copy())
        if step not in (2200,4500,8500,16000):continue
        p=np.stack(history,axis=1);u=np.stack(latent,axis=1);R,E=diagnostics(np.concatenate([p,u],axis=2))
        info=dict(seed=seed,steps=step,seconds=perf_counter()-tic,max_rhat=max(R),min_ess=min(E),
                  rho_ess=E[0],s_ess=E[12],passed=bool(max(R)<=1.01 and min(E)>=400),
                  acceptance=(accepted/(step*2)).tolist(),
                  quantiles=np.quantile(p,[.025,.16,.5,.84,.975],axis=(0,1)).T.tolist())
        (OUT/(label+'.json')).write_text(json.dumps(info,indent=2))
        np.savez_compressed(OUT/(label+'.npz'),physical=p)
        print(step,info['max_rhat'],info['min_ess'],flush=True)
        if info['passed']:return
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--image',action='store_true')
    run(cli.parse_args().image)

