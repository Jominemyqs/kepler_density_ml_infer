"""Freeze proposal tuning separately on each split, then run four exact Metropolis chains."""
import json,sys,time
import numpy as np
import emcee
from scipy.optimize import minimize
from koi1_fit import Model,OUT
from koi98_window_mcmc import FixedProposal,NAMES
from koi97_bench_refine import mixture
from koi97_ablate import diagnostics
from koi1_chart import ShapeChart

def fit(label,side,output=OUT,model_factory=Model):
    tag=f'{label}_{side}';infofile=output/f'mh_{tag}.json'
    if infofile.exists() and json.loads(infofile.read_text())['passed']:return
    tic=time.perf_counter();seed=571321+sum((i+1)*ord(c) for i,c in enumerate(tag));rng=np.random.default_rng(seed)
    if side not in ('all','train','noq2','omit4to7'):raise ValueError('unknown fit split')
    m=model_factory(label)
    if side=='noq2':m.mask=m.m.data['quarter']!=2
    if side=='omit4to7':m.mask=~np.isin(m.m.data['quarter'],[4,5,6,7])
    ch=ShapeChart(m,output);d=len(m.ix)
    def score(y):
        z,j=ch.inverse(np.atleast_2d(y));scores=np.array([m.score(v) for v in z])
        lp=scores[:,0]+j+(scores[:,1] if side=='all' else 0)
        return lp,np.column_stack([z,scores[:,2:],scores[:,1]])
    start=ch.forward(np.zeros(d))[0]
    offset=score(start)[0][0]
    def obj(y):
        v=score(y)[0][0]
        return offset-v if np.isfinite(v) else 1e12
    best=minimize(obj,start,method='BFGS',jac='2-point',options={'maxiter':120,'gtol':.025,'finite_diff_rel_step':.00003})
    center=best.x
    I=.02*np.eye(d);H=np.zeros((d,d));f=obj(center)
    for i,a in enumerate(I):
        H[i,i]=(obj(center+a)+obj(center-a)-2*f)/.02**2
        for j,b in enumerate(I[:i]):
            H[i,j]=H[j,i]=(obj(center+a+b)+obj(center-a-b)-obj(center-a+b)-obj(center+a-b))/(4*.02**2)
    e,V=np.linalg.eigh(H);L=np.linalg.cholesky((V/np.clip(e,.06,2e5))@V.T)
    def raw(u):return center+np.atleast_2d(u)@L.T
    def target(u):return score(raw(u))
    pos=[]
    while len(pos)<2*d+8:
        u=rng.normal(size=d)*.65
        if np.isfinite(target(u)[0][0]):pos.append(u)
    warm=emcee.EnsembleSampler(len(pos),d,lambda u:target(u)[0][0],
                               moves=[(emcee.moves.DEMove(),.7),(emcee.moves.StretchMove(),.3)])
    warm.random_state=np.random.RandomState(seed).get_state()
    warm.run_mcmc(pos,280);pool=warm.get_chain(discard=90,flat=True)
    prop=FixedProposal(*mixture(pool,seed))
    centers=np.argsort(pool[:,0])[(np.array([.1,.35,.65,.90])*len(pool)).astype(int)]
    state=pool[centers].copy();lp,values=target(state)
    hist=[];accept=np.zeros(3)
    # Independent full-support t mixture plus two symmetric local moves.
    for step in range(1,32001):
        move=step%3
        if move==0:
            cand=prop.sample(4,rng);ratio=prop.logpdf(state)-prop.logpdf(cand)
        else:
            delta=pool[rng.integers(len(pool),size=4)]-pool[rng.integers(len(pool),size=4)]
            cand=state+delta*rng.choice([.16,.32,.56,.83],size=(4,1));ratio=0.
        nl,nv=target(cand);take=np.log(rng.random(4))<nl-lp+ratio
        state[take]=cand[take];values[take]=nv[take];lp[take]=nl[take];accept[move]+=sum(take)
        if step>400:hist.append(values.copy())
        if step not in (2200,4500,8500,16000,32000):continue
        chain=np.stack(hist,axis=1);z,p=chain[:,:,:d],chain[:,:,d:-1]
        active=np.ptp(p,axis=(0,1))>1e-10
        r,ess=diagnostics(np.concatenate([z,p[:,:,active]],axis=2))
        passed=bool(np.isfinite(r).all() and np.isfinite(ess).all() and max(r)<=1.01 and min(ess)>=400)
        info=dict(passed=passed,scenario=label,side=side,seed=seed,steps=step,burn=400,
                  seconds=time.perf_counter()-tic,max_rhat=float(np.nanmax(r)),min_ess=float(np.nanmin(ess)),
                  rho_ess=float(ess[d]),acceptance=(accept*3/(4*step)).tolist(),columns=NAMES,
                  rho_medians=np.median(p[:,:,0],axis=1).tolist())
        np.savez_compressed(output/f'mh_{tag}.npz',native=z,physical=p,held_loglike=chain[:,:,-1])
        infofile.write_text(json.dumps(info,indent=2))
        print(tag,step,info['max_rhat'],info['min_ess'],flush=True)
        if passed:return
if __name__=='__main__':
    for label in sys.argv[1:]:
        for side in ['train','all']:fit(label,side)

