"""Common host-level tables, chronological score differences and validation figure."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from prospective_fit import OUT

def run():
    m=pd.read_csv(OUT/'host_models.csv')
    design=pd.read_csv(OUT/'design.csv')
    external=pd.read_csv(OUT/'external.csv')
    events=pd.read_csv(OUT/'event_scores.csv')
    pairs=events.pivot(index=['host','mode','epoch'],columns='task',values='logscore').reset_index()
    pairs['gain']=pairs.conditional-pairs.unconditional
    chunks=[]
    for (host,mode),data in pairs.groupby(['host','mode']):
        for j,idx in enumerate(np.array_split(data.sort_values('epoch').index.to_numpy(),4)):
            if not len(idx):continue
            v=pairs.loc[idx]
            chunks.append(dict(host=host,mode=mode,block=j+1,min_epoch=v.epoch.min(),max_epoch=v.epoch.max(),
                events=len(v),sum_gain=v.gain.sum(),mean_gain=v.gain.mean()))
    pd.DataFrame(chunks).to_csv(OUT/'paired_chronology.csv',index=False)
    rows=[]
    for d in design.itertuples():
        ds=m[m.host==d.host].set_index('mode')
        s,c=ds.loc['source'],ds.loc['circular']
        rec=dict(host=d.host,kic=d.kic,cadence=d.cadence,source=d.source,imaging_rcf=d.image,
                 min_crowdsap=d.crowd,snr=d.snr,catalog_b=d.impact,depth_proxy_ppm=1e6*d.radius_ratio**2)
        flags=[]
        if s.status!='evaluated':
            flags.append('fit unavailable')
        else:
            if not s.computational:flags.append('sampling or integration')
            if not s.support_ok:flags.append('unsupported inner/OOT design')
            if not s.noise_ok:flags.append('calibration-block noise')
            if not s.conditional_ok:flags.append('conditional PPC')
            for k in ['computational','rhat','ess','fine_ess','fine_shift','noise_ok','support_ok','unconditional_ok',
                      'conditional_ok','qualified','rho025','rho16','rho50','rho84','rho975','whole_raw_tail','sd50','primary_flux50',
                      'supported_events','held_events','conditional_sum_event_score','unconditional_sum_event_score']:
                rec[k]=s.get(k,np.nan)
        rec['flags']=', '.join(flags) or 'none'
        if s.get('computational',False) and c.get('computational',False):
            rec.update(source_minus_circular=s.rho50-c.rho50,
                 source_circular_width_ratio=(s.rho84-s.rho16)/(c.rho84-c.rho16),
                 both_qualified=bool(s.qualified and c.qualified))
        ext=external[(external.host==d.host)&(external['mode']=='source')].iloc[0]
        rec['gaia_eligible']=ext.eligible
        rows.append(rec)
    h=pd.DataFrame(rows);h.to_csv(OUT/'hosts.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(10.8,3.8),layout='constrained',sharey=True)
    source=m[m['mode']=='source'].sort_values('host').reset_index(drop=True)
    for ax,key,title in zip(axes,['raw_tail','fold_tail','depth_tail'],['Individual exposures','Folded shape','Event depths']):
        ax.axvspan(.025,.975,color='#e7f1ed')
        for i,r in source.iterrows():
            vals=[r.get(t+'_'+key,np.nan) for t in ['unconditional','conditional']]
            ax.plot(vals,[i,i],color='.6')
            ax.plot(vals[0],i,'o',mfc='white',mec='#164d70',label='Unconditional' if i==0 else None)
            ax.plot(vals[1],i,'d',color='#c25422',label='Conditional' if i==0 else None)
        ax.set(xlim=(-.055,1.055),xlabel='Predictive upper tail',title=title)
    axes[0].set_yticks(range(len(source)),[f'KOI-{r.host} ({r.cadence})' for r in source.itertuples()])
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncols=2)
    fig.savefig(OUT/'predictive_checks.png',dpi=180);plt.close(fig)

    rv=pd.read_csv(OUT/'orbit195_comparison.csv')
    labels=['Circular','Historical CLM','Weak σ=0.10','RV σ=0.10','RV σ=0.20']
    fig,ax=plt.subplots(figsize=(7,3.8),layout='constrained')
    for i,r in enumerate(rv.itertuples()):
        ax.plot([r.rho025,r.rho975],[i,i],color='.6',lw=1)
        ax.plot([r.rho16,r.rho84],[i,i],color='#164d70',lw=4)
        ax.plot(r.rho50,i,'o',color='#164d70')
    ax.axvspan(rv.reference.iloc[0]-rv.sigma.iloc[0],rv.reference.iloc[0]+rv.sigma.iloc[0],color='#d1ae6b',alpha=.3,label='Gaia DR3 ±1 SD')
    ax.set(yticks=range(len(labels)),yticklabels=labels,xlabel='Stellar density (kg/m³)',xscale='log',title='KOI-195.01 · same held-out transit block')
    ax.legend();fig.savefig(OUT/'orbit195.png',dpi=170);plt.close(fig)
if __name__=='__main__':run()

