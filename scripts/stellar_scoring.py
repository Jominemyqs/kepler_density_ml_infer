"""Score real-star posterior predictions on withheld events and external measurements."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import chi2, norm
from archive import ROOT
from stellar_observations import TARGETS, SEISMIC, EXTENSION, MODES, OUT, label
from stellar_mcmc import Fit

LEVELS=[.025,.16,.5,.84,.975]

def crps(draw,y):
    a=np.sort(draw)
    n=len(a)
    return np.mean(abs(a-y)) - (2*np.arange(n)+1-n)@a/n**2

def external(chain,y,sigma,rng):
    # External measurement error model, in kg/m^3. Equal weights over MCMC draws.
    lp=norm.logpdf(y,loc=chain,scale=sigma)
    chain_lp=logsumexp(lp,axis=1)-np.log(lp.shape[1])
    flat=chain.ravel()
    predictive=rng.choice(flat,64000)+rng.normal(0,sigma,64000)
    return dict(reference=y,sigma=sigma,median_difference=np.median(flat)-y,
                log_score=logsumexp(lp)-np.log(lp.size),chain_logscore_range=np.ptp(chain_lp),
                crps=crps(predictive,y),predictive_percentile=np.mean(predictive<y))

def prediction(model,x):
    return np.stack([model.evaluate(u)[0] for u in x])

def held_score(m,mu):
    res=(m.y-mu)@m.inv.T
    Q=(res*res).sum(1)
    lp=-.5*(Q+len(m.y)*np.log(2*np.pi))-np.log(np.diag(m.L)).sum()
    return dict(q_median=np.median(Q),p_Q=np.mean(chi2.sf(Q,len(m.y))),
                log_predictive=logsumexp(lp)-np.log(len(lp)),
                rms_ppm=1e6*np.sqrt(np.mean((m.y-mu.mean(0))**2)))

def weighted_quantiles(v,w):
    j=np.argsort(v);w=w[j];return np.interp(LEVELS,(np.cumsum(w)-w/2)/sum(w),v[j])

def summarize():
    audit=pd.read_csv(ROOT/'data/catalog/current_data_audit.csv').set_index('kic')
    gaia=pd.read_csv(OUT/'gaia_screen.csv').set_index('koi')
    models=[];scores=[];priors=[];observations=[];preds={};blocks=[];numerical=[]
    def score(i,mode,rho,qualified):
        g=gaia.loc[f'K{i:05d}.01']; row=audit.loc[g.kic]
        if isinstance(row,pd.DataFrame): raise ValueError('nonunique benchmark host')
        refs=[]
        if i in SEISMIC:refs.append(('seismic',1000*row.huber_rho,1000*row.huber_e_rho,True))
        if np.isfinite(g.iso_rho):
            refs.append(('DR3',g.rho_dr3_kg_m3,1408*(g.iso_rho_err1-g.iso_rho_err2)/2,bool(g.screen_pass)))
        for src,y,sigma,eligible in refs:
            scores.append(dict(koi=i,mode=mode,source=src,quality_screen=eligible,chain_pass=qualified,
                **external(rho,y,sigma,np.random.default_rng(65300+i))))
    for i in TARGETS:
        obs=dict(np.load(OUT/f'observation_{i}.npz'))
        observations.append(dict(koi=i,cal=sum(obs['split']==0),fit=sum(obs['split']==1),test=sum(obs['split']==2),
                                oot_std=obs['oot_scatter'],oot_lag1=obs['oot_lag1'],total_points=int(obs['total_npoints']),
                                fit_points=int(obs['fit_npoints']),test_points=int(obs['test_npoints'])))
        for mode in [*MODES,*(['blend_eclipse'] if i in (1,5,98) else []), *(['imaging_eclipse'] if i in (5,97) else [])]:
            histories=json.loads((OUT/f'run_{i}_{mode}.json').read_text())
            last=histories[-1]
            with np.load(OUT/f"{i}_{mode}_{last['draws']}.npz") as file: x,p=file['x'],file['physical']
            rho=p[:,:,0];grazing=(p[:,:,1]+p[:,:,2]>1)
            lo,l,med,h,hi=np.quantile(rho,LEVELS)
            out=dict(koi=i,mode=mode,q025=lo,q16=l,median=med,q84=h,q975=hi,halfwidth_pct=50*(h-l)/med,
                grazing=grazing.mean(),max_rhat=last['max_rhat'],min_ess=last['min_ess'],passed=last['passed'],
                seconds=sum(t['elapsed'] for t in histories))
            rng=np.random.default_rng(3022+i);xf=x.reshape(-1,x.shape[-1])
            sel=xf[rng.choice(len(xf),512,replace=False)]
            for side in ('fit','test'):
                m=Fit(i,mode,side); mu=prediction(m,sel)
                out.update({side+'_'+k:v for k,v in held_score(m,mu).items()})
                if side=='test':
                    fine=prediction(Fit(i,mode,side,12),sel[:48])
                    out['max_node_error_sigma']=np.max(abs(fine-mu[:48])/np.sqrt(np.diag(m.cov)))
                    preds[i,mode]=(m,mu)
            # Reweight fine-node likelihood on equal draws from all four chains, preserving prior.
            a,b=Fit(i,mode),Fit(i,mode,order=12)
            indices=np.linspace(0,x.shape[1]-1,min(256,x.shape[1]),dtype=int)
            sub=x[:,indices].reshape(-1,x.shape[-1]);rsub=rho[:,indices].ravel()
            lw=np.array([b.logp(draw)-a.logp(draw) for draw in sub])
            w=np.exp(lw-logsumexp(lw));adj=weighted_quantiles(rsub,w)
            numerical.append(dict(koi=i,mode=mode,ess_fraction=1/(len(w)*(w@w)),median_change=adj[2]-np.median(rsub),
                halfwidth_change=(adj[3]-adj[1]-np.diff(np.quantile(rsub,[.16,.84]))[0])/2, max_node_error_sigma=out['max_node_error_sigma']))
            if mode in ('event_eclipse','blend_eclipse','imaging_eclipse'):
                for j in range(1,6):
                    block=Fit(i,mode,f'block{j}')
                    blocks.append(dict(koi=i,mode=mode,block=j,**held_score(block,prediction(block,sel[:128]))))
            models.append(out)
            score(i,mode,rho,last['passed'])
            if mode in ('event_eclipse','blend_eclipse','imaging_eclipse'):
                for name,ws in [('half_eclipse_errors',np.exp(-1.5*(x[:,:,6:8]**2).sum(2))),
                                ('uniform_e_omega_component_kernel',1/np.hypot(p[:,:,5],p[:,:,6])),
                                ('log_uniform_r_above_0.005',(p[:,:,2]>=.005)/p[:,:,2])]:
                    change=[weighted_quantiles(c,weight)[2] for c,weight in zip(rho,ws)]
                    rel=np.sum(ws)**2/(ws.size*np.sum(ws**2))
                    a,b,c,d,e=weighted_quantiles(rho.ravel(),ws.ravel())
                    priors.append(dict(koi=i,mode=mode,change=name,q025=a,q16=b,median=c,q84=d,q975=e,
                        weight_ess_fraction=rel,chain_median_range=np.ptp(change),parent_passed=last['passed']))
    old=np.load(ROOT/'results/koi97_model_diagnostics/event_noise_chain.npz')['chain'][:,:,-1]
    assert abs(np.median(old)-236.68)<.1
    score(97,'archived_full_window',old,True)
    for filename,rows in [('posterior_models',models),('external_scores',scores),('prior_sensitivity',priors),('event_design',observations),('heldout_blocks',blocks),('quadrature_check',numerical)]:
        pd.DataFrame(rows).to_csv(OUT/(filename+'.csv'),index=False)
    plots(models,scores,preds)

def plots(models,scores,pred):
    fig,axes=plt.subplots(2,3,figsize=(12,6.4),layout='constrained')
    styles={'white_fixed':'fixed LD, circular','white_free':'free LD, circular','white_eclipse':'eclipse, white',
          'event_eclipse':'eclipse, event cov.','blend_eclipse':'third-light test','imaging_eclipse':'imaging prior'}
    for ax,i in zip(axes.ravel(),TARGETS):
        rows=[r for r in models if r['koi']==i]
        for j,r in enumerate(rows):
            color='C0' if r['passed'] else '0.6'
            ax.plot([r['q025'],r['q975']],[j]*2,color=color,lw=1);ax.plot([r['q16'],r['q84']],[j]*2,color=color,lw=3)
            ax.plot(r['median'],j,'o',ms=4,color=color)
        src='seismic' if i in SEISMIC else 'DR3'
        s=next(s for s in scores if s['koi']==i and s['source']==src)
        ax.axvspan(s['reference']-s['sigma'],s['reference']+s['sigma'],color='C1',alpha=.19)
        ax.axvline(s['reference'],color='C1',ls='--')
        ax.set(yticks=range(len(rows)),yticklabels=[styles[r['mode']] for r in rows],xlabel='Stellar density (kg/m³)',title=f'{label(i)} · {src}')
    fig.savefig(OUT/'density_comparison.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(3,2,figsize=(10,7.5),layout='constrained')
    for ax,i in zip(axes.ravel(),TARGETS):
        mode='blend_eclipse' if i in (1,98) else ('imaging_eclipse' if i in (5,97) else 'event_eclipse')
        m,mu=pred[i,mode]
        t=m.d['edges'];center=(t[1:]+t[:-1])*12
        err=np.sqrt(np.diag(m.cov)+mu.var(0))
        ax.axhspan(-1,1,color='.92');ax.axhline(0,color='.5',lw=.5)
        ax.plot(center,(m.y-mu.mean(0))/err,'.-',lw=.7,ms=3)
        ax.set(xlabel='Hours from catalog transit center',ylabel='Residual / predictive SD',title=label(i))
    fig.savefig(OUT/'heldout_residuals.png',dpi=160);plt.close(fig)
if __name__=='__main__':summarize()
