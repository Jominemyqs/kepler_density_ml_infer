"""Matched observed/replicate discrepancies on entire events from each time block."""
import json,sys
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from koi1_fit import Model
from koi1_inputs import OUT

def ppc(m,keep,draws,rng,noise=None):
    idx=np.flatnonzero(keep[m.event])
    ev=m.event[idx];dt=m.data['DT'][idx];sig=m.data['FLUX_ERR'][idx];y=m.y[idx]
    u=m.u[idx];B=np.column_stack([u**j for j in range(4)])*m.active[ev]
    w=sig**-2;oot=abs(dt)>.75*m.fit.row['NEA_DURATION_HR']/24
    adj=np.flatnonzero((ev[1:]==ev[:-1])&oot[1:]&oot[:-1]&(np.diff(dt)*86400<1.5*58.8488))
    def su(v):return np.bincount(ev,weights=v,minlength=m.n)
    G=np.array([[su(oot*w*b*c) for c in B.T] for b in B.T]).transpose(2,0,1)
    inv=np.linalg.pinv(G,hermitian=True)
    edges=np.linspace(-m.data['width'],m.data['width'],85)
    bins=np.clip(np.searchsorted(edges,dt,side='right')-1,0,83);den=np.bincount(bins,weights=w,minlength=84)
    records=[];folds=[]
    if noise:
        from types import SimpleNamespace
        from koi98_gp import GP
        from koi98_gp_prediction import draw
        gp=GP('1',keep[m.event],SimpleNamespace(model=m))
    for grid,sd in draws:
        f=np.interp(dt,m.t,grid)
        if np.max(abs(f[oot]))>1e-10:raise ValueError('reference OOT mask crosses transit')
        fresh=f*sd*rng.normal(size=m.n)[ev]+sig*rng.normal(size=len(dt))*(noise['s'] if noise else 1.)
        if noise:fresh+=draw(gp,noise['amp'],noise['tau'],1,rng)
        # The known OOT WLS operator removes a draw of m B beta exactly.
        stats=[];pair=[]
        for r in [y-f,fresh]:
            rhs=np.stack([su(oot*w*r*b) for b in B.T],axis=1)
            beta=np.einsum('nij,nj->ni',inv,rhs)
            rr=r-(1+f)*(B*beta[ev]).sum(1)
            z=rr/sig;fold=np.bincount(bins,weights=w*rr,minlength=84)/den*1e6
            stats.extend([np.sqrt(np.mean(z[oot]**2)),np.corrcoef(z[adj],z[adj+1])[0,1],
                          np.sqrt(np.mean(fold**2)),np.max(abs(fold))])
            pair.append(fold)
        records.append(stats);folds.append(pair)
    return edges,np.array(records),np.array(folds)

def run(label,model_factory=Model,output=OUT):
    red=label.endswith('ou');base_label=label[:-2] if red else label
    t=model_factory(base_label);m=t.m
    noise=json.loads((output/'ou_oot.json').read_text()) if red else None
    rng=np.random.default_rng(83721);rows=[]
    for i,side in enumerate(('holdout','all')):
        split='all' if i else 'train'
        path=output/(f'ou_{base_label}_{split}.npz' if red else f'mh_{base_label}_{split}.npz')
        with np.load(path) as d:
            x=d['native'];held=None if red else d['held_loglike']
            prob=d['logweight'].ravel() if red else np.zeros(x.shape[0]*x.shape[1])
            cdf=np.cumsum(np.exp(prob-logsumexp(prob)))
        pool=x.reshape(-1,x.shape[-1]);keep=(~t.mask if i==0 else np.ones(m.n,bool))
        def draws():
            for idx in np.searchsorted(cdf,(np.arange(128)+rng.random(128))/128):
                v,p,_=t.decode(pool[idx],False)
                yield m.grid(v,p[8]),p[9]
        edges,stats,folds=ppc(m,keep,draws(),rng,noise)
        np.savez_compressed(output/f'ppc_{label}_{side}.npz',stats=stats,folds=folds,edges=edges)
        row=dict(scenario=label,side=side,events=keep.sum(),points=keep[m.event].sum())
        for j,k in enumerate(('oot_rms','lag1','fold_rms','fold_max')):
            obs,rep=stats[:,j],stats[:,j+4]
            row.update({k:np.median(obs),k+'_lo':np.quantile(rep,.025),k+'_hi':np.quantile(rep,.975),
                        k+'_exceed':int((rep>=obs).sum())})
        if i==0 and held is not None:
            h=held;base=-.5*m.norm[keep].sum()
            score=logsumexp(h)-np.log(h.size)+base
            batch=[logsumexp(v)-np.log(v.size)+base for ch in h for v in np.array_split(ch,8)]
            row.update(log_predictive=score,batch_mcse=np.std(batch,ddof=1)/np.sqrt(len(batch)))
        rows.append(row)
    pd.DataFrame(rows).to_csv(output/f'ppc_{label}.csv',index=False)
if __name__=='__main__':
    for label in sys.argv[1:]:run(label)

