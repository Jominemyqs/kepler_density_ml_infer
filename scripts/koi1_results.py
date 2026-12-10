"""Summarize qualified orbital models and score the frozen physical predictions."""
import json
import itertools
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from koi1_inputs import OUT,ROOT
from stellar_scoring import external,LEVELS

SCENARIOS=[f'O{i}' for i in range(6)]
LABELS=['Circular','Coughlin','IR timing','RV','RV + IR','Weak orbit']
QUANT=['lo95','lo68','median','hi68','hi95']

def summarize():
    intervals=[];cor=[];con=[];scores=[];samples={};overview=[];overlap=[]
    for path in sorted(OUT.glob('mh_*.json')):
        meta=json.loads(path.read_text());label=meta['scenario']
        if not meta['passed']:
            raise ValueError(f'Incomplete chains {path}')
        con.append({k:v for k,v in meta.items() if k not in ('columns','acceptance','rho_medians')}|
                   {'rho_chain_min':min(meta['rho_medians']),'rho_chain_max':max(meta['rho_medians'])})
        if meta['side']=='noq2':
            chain=np.load(path.with_suffix('.npz'))['physical']
            overlap.append(dict(scenario=label,**dict(zip(QUANT,np.quantile(chain[:,:,0],LEVELS))),
                                k=np.median(chain[:,:,6]),max_rhat=meta['max_rhat'],min_ess=meta['min_ess']))
        if meta['side']!='all':continue
        chain=np.load(path.with_suffix('.npz'))['physical']
        p=chain.reshape(-1,chain.shape[-1]);d=dict(zip(meta['columns'],p.T))
        d['e']=np.hypot(d['h'],d['k']);d['rho_conversion']=(np.sqrt(1-d['e']**2)/(1+d['k']))**3
        d['rho_app']=d['rho']/d['rho_conversion']
        d['contact_margin']=1-d['r']-d['b']
        d['u1']=2*np.sqrt(d['q1'])*d['q2'];d['u2']=np.sqrt(d['q1'])*(1-2*d['q2'])
        varying=[k for k in d if np.ptp(d[k])>1e-12]
        C=np.corrcoef([d[k] for k in varying])
        for a,b in itertools.combinations(range(len(varying)),2):
            cor.append(dict(scenario=label,first=varying[a],second=varying[b],pearson=C[a,b]))
        for name,v in d.items():
            intervals.append(dict(scenario=label,parameter=name,**dict(zip(QUANT,np.quantile(v,LEVELS)))))
        q=np.quantile(d['rho'],LEVELS)
        overview.append(dict(scenario=label,**dict(zip(QUANT,q)),frac68_pct=50*(q[3]-q[1])/q[2],
                             grazing=np.mean(d['contact_margin']<0),radius=np.median(d['r']),
                             impact=np.median(d['b']),rho_app=np.median(d['rho_app']),
                             corr_rho_k=np.corrcoef(d['rho'],d['k'])[0,1] if label[:2]!='O0' else np.nan))
        if label in SCENARIOS+['O4linear']:
            # Huber et al., stored independently in the host catalog (g/cm³ -> kg/m³).
            hub=pd.read_csv(ROOT/'data/catalog/current_data_audit.csv')
            ref=hub[hub.kic==11446443].iloc[0]
            score=external(chain[:,:,0],1000*ref.huber_rho,1000*ref.huber_e_rho,np.random.default_rng(83726))
            scores.append(dict(scenario=label,predictive_density=np.exp(score['log_score']),nlpd=-score['log_score'],**score))
            samples[label]=p
    for name,rows in [('convergence',con),('parameter_intervals',intervals),('correlations',cor),
                      ('external_scores',scores),('posteriors',overview),('q2_overlap_check',overlap)]:
        pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False)
    forecast=pd.concat([pd.read_csv(f) for f in sorted(OUT.glob('ppc_*.csv'))],ignore_index=True)
    for label in ['O1','O4']:
        d=pd.read_csv(OUT/f'ou_{label}.csv').iloc[0]
        forecast.loc[(forecast.scenario==label+'ou')&(forecast.side=='holdout'),'log_predictive']=d.log_score
    depths=pd.concat([pd.read_csv(f) for f in OUT.glob('depth_*.csv')],ignore_index=True)
    forecast=forecast.merge(depths.drop(columns='n'),how='left',on=['scenario','side'])
    forecast.to_csv(OUT/'predictive_checks.csv',index=False)
    plot(pd.DataFrame(overview).set_index('scenario'),pd.DataFrame(scores).set_index('scenario'),samples,forecast)

def plot(summary,scores,samples,forecast):
    tags=SCENARIOS+['O4linear'];names=LABELS+['RV + IR, linear LD'];y=np.arange(len(tags))
    fig,(ax,right)=plt.subplots(1,2,figsize=(9.5,4.6),sharey=True,layout='constrained',width_ratios=[2,1])
    hub=scores.loc['O4'];ax.axvspan(hub.reference-hub.sigma,hub.reference+hub.sigma,color='C1',alpha=.22,label='Seismic ±1 SD')
    for i,tag in enumerate(tags):
        s=summary.loc[tag]
        ax.plot([s.lo95,s.hi95],[i,i],color='C0');ax.plot([s.lo68,s.hi68],[i,i],color='C0',lw=5,solid_capstyle='butt')
        ax.plot(s['median'],i,'o',c='k',ms=4)
    ax.set(yticks=y,yticklabels=names,xlabel='Physical stellar density (kg/m³)',title='Transit posterior · 68% and 95%')
    ax.invert_yaxis();ax.legend(fontsize=8)
    right.barh(y,scores.loc[tags,'crps'],height=.52,color='#507e80')
    right.set(xlabel='CRPS (kg/m³)',title='External seismic prediction')
    fig.savefig(OUT/'density_validation.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(10,6.3),layout='constrained')
    for ax,tag,name in zip(axes.flat,SCENARIOS,LABELS):
        p=samples[tag];ix=np.random.default_rng(2741).choice(len(p),min(len(p),4000),replace=False)
        ax.scatter(p[ix,6],p[ix,0],s=2,c=p[ix,4],cmap='viridis',vmin=0,vmax=1,alpha=.42,rasterized=True)
        ax.set(title=f'{tag} · {name}',xlabel='k = e sin ω',ylabel='Physical density (kg/m³)')
    fig.colorbar(plt.cm.ScalarMappable(cmap='viridis',norm=plt.Normalize(0,1)),ax=axes.ravel().tolist(),label='Quadratic limb darkening q₂',shrink=.8)
    fig.savefig(OUT/'density_ridges.png',dpi=160);plt.close(fig)
    fig,(ax,bx)=plt.subplots(2,1,figsize=(8.5,6.4),layout='constrained',height_ratios=[2,1.2])
    s=np.load(OUT/'ppc_O4ou_holdout.npz');f=s['folds'];hours=(s['edges'][:-1]+s['edges'][1:])*12
    lo,hi=np.quantile(f[:,1,:],[.025,.975],axis=0)
    ax.fill_between(hours,lo,hi,color='C0',alpha=.2,label='Pointwise 95% replicate interval')
    ax.plot(hours,np.median(f[:,0,:],axis=0),'.-',c='k',ms=4,lw=.8,label='Held-out residual')
    ax.axhline(0,c='.6',lw=.7);ax.set(xlabel='Hours from predicted center',ylabel='Folded residual (ppm)',title='RV + IR · late quarters · OU sensitivity');ax.legend(fontsize=8)
    subset=forecast[(forecast.side=='holdout')&forecast.scenario.isin(tags)].set_index('scenario').loc[tags]
    bx.errorbar(subset.log_predictive-subset.loc['O0','log_predictive'],y,xerr=2*subset.batch_mcse,fmt='o')
    bx.set(yticks=y,yticklabels=tags,xlabel='Joint held-out log score minus O0 (nats)',title='White models · bars show ±2 batch MCSE of each score')
    bx.invert_yaxis();bx.axvline(0,ls=':',color='gray')
    fig.savefig(OUT/'heldout_validation.png',dpi=160);plt.close(fig)

if __name__=='__main__':summarize()

