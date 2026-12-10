"""Predict fresh events using each complementary-quarter posterior."""
import sys
import numpy as np
import pandas as pd
from scipy.stats import chi2
from koi98_scale import OUT,GP,Target,normalized
from koi98_gp_prediction import draw
from koi98_window_validate import diagnostic,whitened_residual_stats

def evaluate(block,kernel,reps=256):
    tag=f'98_omit{block}';lab=f'{tag}_N{kernel}'
    data=np.load(OUT/(lab+('_shift' if kernel else '')+'.npz'))
    xs=data['x'].reshape(-1,data['x'].shape[-1]);ps=data['physical'].reshape(-1,13)
    w=normalized(data['logweight'].ravel())
    target=Target(tag);m=target.model;sel=~target.mask[m.event];gp=GP(tag,sel,target)
    sigma=gp.args[2];flux=gp.args[4];dt=m.data['DT'][sel]
    edges=np.linspace(-m.data['width'],m.data['width'],85)
    bins=np.clip(np.searchsorted(edges,dt,side='right')-1,0,83)
    wt=sigma**-2;denom=np.bincount(bins,weights=wt,minlength=84)
    events=[]
    for j in gp.events:
        ix=np.flatnonzero(gp.event==j)
        oot=np.abs(dt[ix])>.75*m.fit.row['NEA_DURATION_HR']/24
        adj=oot[:-1]&oot[1:]&(np.diff(dt[ix])*86400<1.5*58.8488)
        B=np.polynomial.polynomial.polyvander(gp.args[3][ix],m.data['order'][j])
        events.append((ix,oot,adj,B))
    result=[]
    for free in (False,True):
        rng=np.random.default_rng(45213+kernel*17+block)
        prob=w if free else np.full(len(w),1/len(w))
        ids=np.searchsorted(np.cumsum(prob),(rng.random(reps)+np.arange(reps))/reps)
        records=[];obs_folds=[];rep_folds=[]
        for i in ids:
            x=xs[i];p=ps[i];s=p[12] if free else 1.
            a,tau=p[10:12] if free or not kernel else np.exp(x[-2:])
            v,_,_=target.decode(x[:-2] if kernel else x);grid=m.grid(v,p[8])
            gp.args[2]=np.ascontiguousarray(sigma*s)
            _,rhs,prec=gp.terms(grid,a,tau,kernel or 1)
            A,G=rhs[gp.events],prec[gp.events]
            tail=chi2.sf(np.sum(A*A/(G*(1+p[9]**2*G))),len(G))
            red=draw(gp,a,tau,kernel,rng) if kernel else np.zeros(len(dt))
            white=s*rng.normal(size=len(dt));f=np.interp(dt,m.t,grid)
            stats=np.zeros((2,6));folds=np.zeros((2,84))
            for ix,oot,adj,B in events:
                err=sigma[ix]
                design=np.column_stack([.05*B*(1+f[ix,None]),p[9]*f[ix]])/err[:,None]
                obs=(flux[ix]-f[ix])/err
                rep=design@rng.normal(size=design.shape[1])+red[ix]/err+white[ix]
                Z=design[oot];coef=np.linalg.solve(np.eye(Z.shape[1])+Z.T@Z,Z.T)
                for j,z in enumerate((obs,rep)):
                    stats[j]+=whitened_residual_stats(z,design,oot,adj)
                    residual=(z-design@(coef@z[oot]))*err
                    folds[j]+=np.bincount(bins[ix],weights=residual*wt[ix],minlength=84)
            records.append([*diagnostic(stats[0]),*diagnostic(stats[1]),tail])
            obs_folds.append(folds[0]*1e6/denom);rep_folds.append(folds[1]*1e6/denom)
        stat=np.array(records);obs=np.array(obs_folds);rep=np.array(rep_folds)
        row=dict(block=block,kernel=kernel,free=free,depth_p=stat[:,-1].mean(),reps=reps)
        for name,dat,sim in [('scatter',stat[:,0],stat[:,2]),('lag1',stat[:,1],stat[:,3]),
                             ('rms',np.sqrt((obs**2).mean(1)),np.sqrt((rep**2).mean(1)))]:
            row[name]=np.sqrt(np.mean(obs.mean(0)**2)) if name=='rms' else np.median(dat)
            row[name+'_lo'],row[name+'_hi']=np.quantile(sim,[.025,.975])
            row[name+'_p']=np.mean(sim>=dat)
        result.append(row)
        np.savez_compressed(OUT/f'ppc_{lab}_{int(free)}.npz',edges=edges,observed=obs,replicate=rep,statistics=stat)
    pd.DataFrame(result).to_csv(OUT/f'ppc_{lab}.csv',index=False)
if __name__=='__main__':evaluate(*map(int,sys.argv[1:]))

