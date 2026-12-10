"""Posterior predictive checks of the frozen projected models and confounding diagnostics."""
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import chi2
from koi1_season_validation import OUT,design,evidence

def assess(d,kind,n=80):
    q=d.quarter.to_numpy();a=~d.holdout.to_numpy();b=~a
    y=d.depth_offset.to_numpy();err=d.formal_sd.to_numpy()
    X,offset=design(q,d.crowdsap.to_numpy(),a,'roll' if kind.startswith('adjusted_') else kind)
    y=y-offset
    if kind in ('fitted_crowd','adjusted_crowd','adjusted_throughput'):
        feature=d.flfrcsap.to_numpy() if kind=='adjusted_throughput' else d.crowdsap.to_numpy()
        X=np.c_[X,feature/feature[a].mean()-1]
        coef=X.shape[1]-1
    else:coef=None
    quarter_effect=kind=='roll_quarter' or kind.startswith('adjusted_')
    taus=np.exp(-9+(np.arange(n)+.5)*6/n) if quarter_effect else [0.]
    sd=np.exp(-8+(np.arange(n)+.5)*6/n)
    records=[]
    for tau in taus:
        B=np.c_[X,tau*(q[:,None]==np.unique(q))] if quarter_effect else X
        for s in sd:
            noise=s*s+err*err
            W=1/noise[a];Z=B[a];A=np.eye(B.shape[1])+(Z.T*W)@Z;V=np.linalg.inv(A)
            rhs=Z.T@(W*y[a]);mu=V@rhs
            ll=-.5*(np.sum(np.log(2*np.pi*noise[a])+y[a]**2*W)+np.linalg.slogdet(A)[1]-rhs@mu)
            Z=B[b];W=1/noise[b];r=y[b]-Z@mu;Anew=A+(Z.T*W)@Z
            rhs=Z.T@(W*r);Q=(W*r)@r-rhs@np.linalg.solve(Anew,rhs)
            pred=-.5*(np.sum(np.log(2*np.pi*noise[b]))+np.linalg.slogdet(Anew)[1]-np.linalg.slogdet(A)[1]+Q)
            records.append([ll,pred,chi2.sf(Q,b.sum()),mu[coef] if coef is not None else 0,np.sqrt(V[coef,coef]) if coef is not None else 0,s,tau])
    v=np.array(records);w=np.exp(v[:,0]-logsumexp(v[:,0]))
    out=dict(model=kind,log_score=logsumexp(v[:,0]+v[:,1])-logsumexp(v[:,0]),joint_tail=w@v[:,2])
    if coef is not None:
        rng=np.random.default_rng(81605);sub=v[rng.choice(len(w),60000,p=w)]
        out.update(zip(['slope_lo','slope','slope_hi'],np.quantile(rng.normal(sub[:,3],sub[:,4]),[.025,.5,.975])))
    return out

def run():
    d=pd.read_csv(OUT/'event_depths.csv').query("template=='central' and quarter!=0")
    kinds=['constant','crowding','roll','roll_quarter','fitted_crowd','adjusted_crowd','adjusted_throughput']
    pd.DataFrame([assess(d,k) for k in kinds]).to_csv(OUT/'quarter_predictive.csv',index=False)
    r=[]
    for k in kinds[:4]:
        base=evidence(d,k);fine=evidence(d,k,120)
        r.append(dict(model=k,block_80=base[0],block_120=fine[0],max_change=np.max(abs(base-fine))))
    pd.DataFrame(r).to_csv(OUT/'quarter_grid_check.csv',index=False)
if __name__=='__main__':run()

