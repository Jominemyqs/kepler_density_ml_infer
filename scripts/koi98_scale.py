"""Full-window error-scale extension, using exact likelihood-ratio updates."""
import json
import sys
from time import perf_counter
import numpy as np
from scipy.special import logsumexp, expit, logit
from scipy.stats import t as student
from koi98_gp import GP, ROOT, Target
from koi98_gp_prediction import chain
from koi98_window_validate import samples
from koi98_window_mcmc import NAMES

OUT=ROOT/'results/koi98_noise_scale'
OUT.mkdir(exist_ok=True)
LIMIT=np.log([.75,1.25])
LEVELS=[.025,.16,.5,.84,.975]

def quantiles(v,w):
    ix=np.argsort(v)
    return np.interp(LEVELS,np.cumsum(w[ix])/w.sum(),v[ix])

def normalized(logw):
    return np.exp(logw-logsumexp(logw))

def gram_likelihood(gp,grid,sd,amp,tau,kernel,scale):
    # C=s² K(a/s,tau); random-effect priors keep their original scale.
    gram,ld=gp.moments(grid,amp/scale,tau,kernel or 1)
    n=np.bincount(gp.event,minlength=gp.m.n)
    noise_var=scale**2
    load=np.column_stack([.05*gp.m.active,np.full(gp.m.n,sd)])
    cross=gram[:,0,1:]*load
    G=gram[:,1:,1:]*load[:,None,:]*load[:,:,None]
    eig,V=np.linalg.eigh(G)
    eig=np.maximum(0,eig)
    sq=(np.einsum('nji,nj->ni',V,cross))**2
    denom=noise_var+eig
    quad=(gram[:,0,0]-np.sum(sq/denom,axis=1))/noise_var
    logdet=ld+n*np.log(noise_var)+np.log1p(eig/noise_var).sum(1)
    loglike=-.5*(n*np.log(2*np.pi)+logdet+quad)
    # Posterior-mean residual norm in the noise metric. Used only for proposals.
    residual=quad-np.sum(sq/denom**2,axis=1)
    residual_df=n-(eig/denom).sum(1)
    return loglike,residual,residual_df

def transport_slope(gp,target,grid,sd,noise,kernel):
    # Conditional curvature in log noise coordinates; only the training events
    # enter this proposal. The full target density is always evaluated.
    def objective(delta):
        a,tau=np.exp(np.log(noise)+delta[1:])
        return -gram_likelihood(gp,grid,sd,a,tau,kernel,np.exp(delta[0]))[0][target.mask].sum()
    E=np.diag([.002,.018,.03]);H=np.zeros((3,3));f=objective(np.zeros(3))
    for i,u in enumerate(E):
        H[i,i]=(objective(u)+objective(-u)-2*f)/u[i]**2
        for j,v in enumerate(E[:i]):
            H[j,i]=H[i,j]=(objective(u+v)-objective(u-v)-objective(-u+v)+objective(-u-v))/(4*u[i]*v[j])
    eig,V=np.linalg.eigh(H[1:,1:])
    slope=-(V/np.maximum(eig,10))@V.T@H[1:,0]
    lo=np.log([1.,.5]);span=np.log([250.,30.])-lo
    z=(np.log(noise)-lo)/span
    return slope/(span*z*(1-z))

def transport(noise,log_s,slope):
    lo=np.log([1.,.5]);span=np.log([250.,30.])-lo
    z=(np.log(noise)-lo)/span;u=expit(logit(z)+log_s*slope)
    return np.exp(lo+span*u),np.log(u*(1-u)/(z*(1-z))).sum()

def run(tag,kernel,imaging=False,shift=False):
    label=f'{tag}_N{kernel}'+('_image' if imaging else '')
    out=OUT/(label+('_shift' if shift else '')+'.npz')
    if out.exists() and out.with_suffix('.json').exists():return
    seed=487200+int(shift)*10007+sum((j+1)*ord(c) for j,c in enumerate(label))
    rng=np.random.default_rng(seed);tic=perf_counter()
    target=Target(tag);m=target.model;gp=GP(tag,target=target)
    if kernel:info,c=chain(label);xx,pp=c['x'],c['physical']
    else:info,xx,pp=samples(tag)
    if not info['passed']:raise ValueError('unqualified reference')
    train=target.mask;test=~train
    slope=None
    if shift:
        native=xx[0,len(xx[0])//2];v,p,_=target.decode(native[:-2])
        slope=transport_slope(gp,target,m.grid(v,p[8]),p[9],np.exp(native[-2:]),kernel)
    n=min(1200,xx.shape[1])
    phys=[];xs=[];stats=[];idx=[]
    for ch,pch in zip(xx,pp):
        # Independent random index in each chronological interval, preserving batches.
        ids=np.array([rng.choice(v) for v in np.array_split(np.arange(len(ch)),n)])
        part=[];records=[]
        for row,p in zip(ch[ids],pch[ids]):
            v,par,_=target.decode(row[:-2] if kernel else row)
            a,tau=p[-2:] if kernel else (0.,1.)
            grid=m.grid(v,p[8])
            fixed,q,df=gram_likelihood(gp,grid,p[9],a,tau,kernel,1.)
            center=.5*np.log(q[train].sum()/df[train].sum())
            width=1.08/np.sqrt(2*df[train].sum())
            log_s=center+width*rng.standard_t(7)
            scale=np.exp(log_s)
            jac=0.
            if shift:(a,tau),jac=transport([a,tau],log_s,slope)
            free=gram_likelihood(gp,grid,p[9],a,tau,kernel,scale)[0]
            lw=(free-fixed)[train].sum()-student.logpdf((log_s-center)/width,7)+np.log(width)+jac
            if not LIMIT[0]<log_s<LIMIT[1]:lw=-np.inf
            records.append([lw,fixed[test].sum(),free[test].sum()])
            part.append([*p[:10],a,tau,scale])
        phys.append(part);stats.append(records);xs.append(ch[ids]);idx.append(ids)
    p=np.array(phys);stats=np.array(stats);lw=stats[:,:,0];w=normalized(lw)
    np.savez_compressed(out,physical=p,x=xs,source_indices=idx,logweight=lw,
                        fixed_test=stats[:,:,1],free_test=stats[:,:,2])
    def summary(pi,wi):
        return np.array([quantiles(col,wi.ravel()) for col in pi.reshape(-1,13).T])
    q=summary(p,w);uniform=np.ones_like(w)/w.size;old=summary(p,uniform)
    splits=[]
    for pc,wc in zip(p,w):
        for sub in np.array_split(np.arange(len(pc)),8):
            splits.append([summary(pc[sub],wc[sub])[0],summary(pc[sub],np.ones(len(sub)))[0]])
    splits=np.array(splits)
    full_old=np.quantile(pp[:,:,0],LEVELS,axis=(0,1))
    diff=splits[:,0]-splits[:,1]
    report=dict(label=label,columns=NAMES+['amp_ppm','scale_min','s'],kernel=kernel,tag=tag,seed=seed,
        seconds=perf_counter()-tic,source_seed=info['seed'],source_rhat=info['max_rhat'],
        source_min_ess=info['min_ess'],n=int(w.size),weight_ess=1/(w*w).sum(),max_weight=w.max(),
        per_chain_ess=[1/np.sum(normalized(c)**2) for c in lw],source_density=full_old.tolist(),
        quantiles=q.tolist(),paired_rho_delta=(q[0]-old[0]).tolist(),
        paired_delta_mcse=(diff.std(0,ddof=1)/np.sqrt(len(diff))).tolist(),
        free_mcse=(splits[:,0].std(0,ddof=1)/np.sqrt(len(diff))).tolist(),
        chain_density_medians=[quantiles(pc[:,0],wc)[2] for pc,wc in zip(p,w)],
        noise_proposal_slope=None if slope is None else slope.tolist())
    if test.any():
        f=stats[:,:,1];u=stats[:,:,2]
        base=logsumexp(f)-np.log(f.size);score=logsumexp(lw+u)-logsumexp(lw)
        delta=[]
        for ci in range(4):
            for ids in np.array_split(np.arange(n),4):
                a,b,c=lw[ci,ids],u[ci,ids],f[ci,ids]
                delta.append(logsumexp(a+b)-logsumexp(a)-logsumexp(c)+np.log(len(ids)))
        report.update(fixed_score=base,free_score=score,delta_score=score-base,
            delta_score_batch_se=np.std(delta,ddof=1)/4,
            free_score_ess=1/np.sum(normalized(lw+u)**2),fixed_score_ess=1/np.sum(normalized(f)**2))
    out.with_suffix('.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(label,'ESS',round(report['weight_ess']),'s',q[-1,2],flush=True)
if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser()
    cli.add_argument('tag')
    cli.add_argument('kernel',type=int,choices=[0,1,2])
    cli.add_argument('--image',action='store_true')
    cli.add_argument('--shift',action='store_true')
    args=cli.parse_args()
    run(args.tag,args.kernel,args.image,args.shift)

