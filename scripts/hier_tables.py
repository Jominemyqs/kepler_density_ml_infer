"""Assemble qualified draws, forecast MC diagnostics and known-truth recovery summaries."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import logsumexp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from hier_events import OUT,DEV,MIX,quantile
from scipy.stats import binomtest


def summarize(label):
    d=pd.read_csv(OUT/f'models_{label}.csv')
    z=np.load(OUT/f'bridge_{label}.npz')
    weights=np.load(OUT/f'weights_{label}.npz')
    checks=pd.read_csv(OUT/f'ppc_{label}.csv')
    d=d.merge(checks,on=['host','model'],validate='one_to_one')
    for i,r in d.iterrows():
        m=r.model;w=weights[m];ix,_=MIX[m]
        wx=w.sum(1);qs=quantile(z['physical'][:,-1]*100,wx)
        if r.valid:d.loc[i,['sd16_pct','sd50_pct','sd84_pct']]=qs[1:4]
        lw=np.full(w.shape,-np.inf);np.log(w,out=lw,where=w>0)
        a=lw+z['log'][:,4,ix]
        norm=logsumexp(a)
        def group_logmass(v):return logsumexp(v.reshape(4,-1),axis=1)
        chain_scores=group_logmass(a)-group_logmass(lw)
        for j,val in enumerate(chain_scores):d.loc[i,f'conditional_chain{j}']=val
        wp=np.exp(logsumexp(a,axis=1)-norm)
        d.loc[i,'score_numerator_ess']=1/(wp@wp)
        d.loc[i,'conditional_ok']=bool(r.flat==r.draws and all(.025<=u<=.975 for u in (r.raw,r.fold,r.depth)))
        d.loc[i,'support_ok']=bool(r.supported>=max(5,.5*r.held) and r.flat==r.draws)
    return d


def coverage():
    fits=pd.concat([pd.read_csv(OUT/f'recovery_{h}.csv') for h in (830,7259)])
    rows=[]
    for (host,g,m),d in fits.groupby(['host','generator','fit']):
        r=dict(host=host,generator=g,model=m,n=len(d),median_error=np.median(d.q50-d.rho),median_width=d.width.median())
        for c in [68,95]:
            count=int(d[f'inside{c}'].sum())
            ci=binomtest(count,len(d)).proportion_ci(.95,method='wilson')
            r.update({f'covered{c}':count,f'coverage{c}':count/len(d),f'lo{c}':ci.low,f'hi{c}':ci.high})
        rows.append(r)
    pd.DataFrame(rows).to_csv(OUT/'coverage.csv',index=False)


def tables(hosts):
    rows=[]
    for host in hosts:
        d=summarize(host)
        for model in ('M1','M2'):
            if bool(d.loc[d.model==model,'valid'].iloc[0]):continue
            for path in sorted(OUT.glob(f'models_{host}_{model}_h*.csv')):
                label=path.stem[7:]
                if not (OUT/f'ppc_{label}.csv').exists():continue
                candidate=summarize(label)
                d=pd.concat([d[d.model!=model],candidate],ignore_index=True)
                if bool(candidate.valid.iloc[0]):break
        rows.append(d)
    d=pd.concat(rows,ignore_index=True)
    d['qualified']=d.valid & d.conditional_ok & d.support_ok & d.noise_ok
    d['cohort']=np.where(d.host.isin(DEV),'development','confirmation')
    for host,g in d.groupby('host'):
        base=g[g.model=='M0'].iloc[0]
        for col in ['conditional','inner','whole','rho50']:
            d.loc[g.index,'delta_'+col]=g[col]-base[col]
        for left,right,key in [('M1','M0','hierarchy'),('M2','M1','ou'),('M2','M0','both')]:
            a=g[g.model==left].iloc[0];b=g[g.model==right].iloc[0]
            cols=[f'conditional_chain{i}' for i in range(4)]
            ac=a[cols].astype(float).values;bc=b[cols].astype(float).values
            se=(np.std(ac-bc,ddof=1)/2 if a.method==b.method else np.hypot(a.conditional_mcse,b.conditional_mcse))
            mask=(d.host==host)&(d.model==left)
            d.loc[mask,f'{key}_gain']=a.conditional-b.conditional
            d.loc[mask,f'{key}_mcse']=se
        d.loc[g.index,'width_ratio']=(g.rho84-g.rho16)/(base.rho84-base.rho16)
    return d


def graph(d):
    fig,axes=plt.subplots(1,3,figsize=(12,4.3),layout='constrained')
    hosts=list(dict.fromkeys(d.host));colors=['#546779','#16675e','#aa511f']
    for j,(m,col) in enumerate(zip(MIX,colors)):
        sub=d[(d.model==m)&d.valid]
        x=np.array([hosts.index(h) for h in sub.host])+(j-1)*.17
        axes[0].errorbar(x,sub.rho50,yerr=[sub.rho50-sub.rho16,sub.rho84-sub.rho50],fmt='o',capsize=2,color=col,label=m)
        axes[1].scatter(x,sub.fold,color=col,s=22)
        resolved=sub.score_numerator_ess.to_numpy()>=10
        axes[2].scatter(x[resolved],sub.delta_conditional[resolved],color=col,s=22)
        axes[2].scatter(x[~resolved],sub.delta_conditional[~resolved],facecolors='none',edgecolors=col,s=27)
    for a in axes:
        a.set_xticks(range(len(hosts)),hosts);a.set_xlabel('KOI host');a.axvline(2.5,ls=':',color='.6')
    axes[0].set_ylabel('Stellar density (kg m$^{-3}$), 68%');axes[0].legend(frameon=False)
    axes[1].set_ylabel('Conditional folded-shape upper tail');axes[1].set_ylim(-.04,1.04);axes[1].axhspan(.025,.975,color='.92',zorder=-1)
    axes[2].set_ylabel('Conditional block log score gain (nat)');axes[2].set_yscale('symlog',linthresh=2);axes[2].axhline(0,lw=.6,color='.5')
    fig.savefig(OUT/'model_comparison.png',dpi=170);plt.close(fig)
    c=pd.read_csv(OUT/'coverage.csv')
    fig,ax=plt.subplots(figsize=(7.4,4.2),layout='constrained')
    groups=list(c.groupby(['host','generator'],sort=True))
    for j,(m,col) in enumerate(zip(MIX,colors)):
        a=pd.DataFrame([g[g.model==m].iloc[0] for _,g in groups])
        x=np.arange(len(a))+(j-1)*.19
        ax.errorbar(x,a.coverage68,yerr=[a.coverage68-a.lo68,a.hi68-a.coverage68],fmt='o',capsize=2,color=col,label=m)
    ax.axhline(.68,c='.3',ls='--');ax.set_xticks(range(len(groups)),[f'{h}\n{g}' for (h,g),_ in groups]);ax.set_xlabel('LC timestamps (KOI) and generating model')
    ax.set_ylabel('68% density coverage (95% Wilson interval)');ax.legend(ncol=3);fig.savefig(OUT/'simulation_coverage.png',dpi=170);plt.close(fig)


if __name__=='__main__':
    coverage()
    d=tables([830,183,7259,188,850]);d.to_csv(OUT/'comparison.csv',index=False);graph(d)

