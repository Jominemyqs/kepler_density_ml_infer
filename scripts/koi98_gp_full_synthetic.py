"""Full-window injections at KOI-98-like geometry, using the broad analysis priors.
Bridge from each real posterior to the independently simulated likelihood. The
reported overlap and between-chain shifts determine whether this is informative.
"""
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from koi98_gp import GP,Target,OUT
from koi98_window_validate import samples
from koi98_gp_prediction import draw,chain
from koi98_gp_white import weights

def run():
    target=Target('98_all');m=target.model;gp=GP('98_all',target=target)
    _,x,p=samples('98_all');p=p.reshape(-1,10);x=x.reshape(-1,10)
    # Select a typical physical configuration only to generate data.
    med=np.median(p,axis=0);idx=np.argmin((((p-med)/p.std(0))**2).sum(1))
    v,truth,_=target.decode(x[idx]);grid=m.grid(v,truth[8])
    f=np.interp(m.data['DT'],m.t,grid);event=m.event
    rng=np.random.default_rng(255791);rows=[]
    for kernel,amp,tau in [(1,54.,13.),(2,51.,10.5)]:
        baseline=(rng.normal(0,.05,(m.n,4))*m.active)[event]
        base=sum(baseline[:,i]*m.u**i for i in range(4))
        flux=f+(1+f)*base+f*rng.normal(0,truth[9],m.n)[event]+draw(gp,amp,tau,kernel,rng)+m.data['FLUX_ERR']*rng.normal(size=len(f))
        sim=GP('98_all',target=target,flux=flux)
        for fit in (0,kernel):
            if fit:
                info,c=chain(f'98_all_N{fit}');xx=c['x'];pp=c['physical']
            else:
                info,xx,pp=samples('98_all')
            ratios=[];phys=[]
            for cx,cp in zip(xx,pp):
                ids=rng.choice(len(cx),min(720,len(cx)),replace=False)
                rat=[]
                for theta in cx[ids]:
                    native=theta[:-2] if fit else theta
                    vv,pv,_=target.decode(native);fg=m.grid(vv,pv[8])
                    ha,ht=np.exp(theta[-2:]) if fit else (0.,8.)
                    old=gp.logs(fg,pv[9],ha,ht,fit or 1)
                    new=sim.logs(fg,pv[9],ha,ht,fit or 1)
                    rat.append((new-old).sum())
                ratios.append(rat);phys.append(cp[ids])
            ratios=np.array(ratios);phys=np.array(phys)
            qs,ess=weights(phys.reshape(-1,phys.shape[-1]),ratios.ravel())
            maxw=np.exp(ratios.max()-logsumexp(ratios))
            chain_medians=[weights(vv,rr)[0][0][2] for vv,rr in zip(phys,ratios)]
            for j,key,true in [(0,'rho',truth[0]),(8,'fraction',truth[8]),(9,'sd',truth[9])]+([(10,'amp',amp),(11,'tau',tau)] if fit else []):
                q=qs[j];rows.append(dict(truth_kernel=kernel,fit_kernel=fit,param=key,truth=true,q025=q[0],q16=q[1],median=q[2],q84=q[3],q975=q[4],
                    weight_ess=ess,max_weight=maxw,draws=ratios.size,rho_median_spread=np.ptp(chain_medians),proposal_seed=info['seed']))
            np.savez_compressed(OUT/f'injection_truth{kernel}_fit{fit}.npz',physical=phys,log_ratio=ratios,truth=truth,noise=[amp,tau])
    pd.DataFrame(rows).to_csv(OUT/'full_injection.csv',index=False)
if __name__=='__main__':run()

