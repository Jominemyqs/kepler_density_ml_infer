"""Independent numerical check using N0 posterior samples and exact likelihood ratios."""
import sys
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from koi98_gp_fit import GP,Target,OUT,BOUNDS,noise_proposal,Proposal,imaging_logratio
from koi98_gp_white import weights
from koi98_window_validate import samples

def run(tag):
    out=OUT/f'bridge_{tag}.csv'
    if out.exists():return
    target=Target(tag);m=target.model;gp=GP(tag,target.mask[m.event],target)
    info,x,p=samples(tag);rng=np.random.default_rng(4831+sum(map(ord,tag)))
    rows=[]
    for ker in (1,2):
        v,phys,_=target.decode(x[0,0]);center,cov=noise_proposal(gp,m.grid(v,phys[8]),phys[9],ker)
        proposal=Proposal(center,cov,7);logw=[];params=[]
        for xx,pp in zip(x,p):
            n=min(len(xx),640);idx=rng.choice(len(xx),n,replace=False)
            h=proposal.rvs(n,rng);lq=proposal.logpdf(h);w=[]
            for j,z in enumerate(xx[idx]):
                v,phys,_=target.decode(z);grid=m.grid(v,phys[8]);amp,tau=np.exp(h[j])
                if np.any(h[j]<BOUNDS[:,0]) or np.any(h[j]>BOUNDS[:,1]):w.append(-np.inf);continue
                event=gp.logs(grid,phys[9],amp,tau,ker)
                old=m.likelihood(m.terms(grid),phys[9])-.5*m.norm
                w.append((event-old)[gp.events].sum()-lq[j])
            logw.append(w);params.append(np.c_[pp[idx],np.exp(h)])
        logw=np.array(logw);params=np.array(params)
        for image in ([False,True] if tag=='98_all' else [False]):
            ww=logw.copy()
            if image:ww+=np.array([[imaging_logratio(v) for v in ch] for ch in params])
            vals=params.reshape(-1,12);q,ess=weights(vals,ww.ravel())
            meds=[weights(ch,w)[0][0][2] for ch,w in zip(params,ww)]
            rows.append(dict(tag=tag,kernel=ker,imaging=image,draws=ww.size,weight_ess=ess,
                max_weight=np.exp(ww.max()-logsumexp(ww)),rho025=q[0][0],rho16=q[0][1],rho50=q[0][2],
                rho84=q[0][3],rho975=q[0][4],chain_median_range=np.ptp(meds),amp=q[10][2],tau=q[11][2]))
    pd.DataFrame(rows).to_csv(out,index=False)
if __name__=='__main__':run(sys.argv[1])

