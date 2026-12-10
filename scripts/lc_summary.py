"""Host-level validation, paired synthetic uncertainty, and scientific figures."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import binomtest
from lc_design import OUT
from population_data import OLD as EXTERNAL


def design_table():
    parts=[]
    for name in ['development','fresh']:
        d=pd.read_csv(OUT/(name+'_events.csv'))
        for (host,k,c),v in d.groupby(['host','kic','cadence']):
            row=dict(cohort=name,host=host,kic=k,cadence=c,events=len(v),adequate_count=v.adequate.sum(),
                     adequate_fraction=v.adequate.mean(),design_difficulty=v.adequate.mean()<.5,
                     unresolved_event_tau=v.log_tau_info.median()<1)
            for col in ['n_inner','n_eff','ingress','egress','ingress_exp','oot_left','oot_right','oot_adjacent',
                        'impact_efficiency','duration_efficiency','depth_scatter_info','log_tau_info','conditional_duration_info']:
                row[col]=v[col].median()
            parts.append(row)
    out=pd.DataFrame(parts);out.to_csv(OUT/'host_design.csv',index=False)
    return out


def recovery():
    d=pd.read_csv(OUT/'synthetic.csv')
    rows=[];pairs=[]
    rng=np.random.default_rng(607929)
    for (host,gen),v in d.groupby(['host','generator']):
        pivot=v.pivot(index='case',columns='fitted',values='inside68')
        delta=pivot.M1.astype(float)-pivot.M0.astype(float)
        draws=rng.choice(delta,(4000,len(delta))).mean(1)
        pairs.append(dict(host=host,generator=gen,delta_coverage68=delta.mean(),
                          boot025=np.quantile(draws,.025),boot975=np.quantile(draws,.975)))
        for fit,a in v.groupby('fitted'):
            row=dict(host=host,generator=gen,fitted=fit,cases=len(a),median_error=a.error.median(),
                     median_width=a.width68.median())
            for level in [68,95]:
                x=a[f'inside{level}']
                ci=binomtest(x.sum(),len(x)).proportion_ci(method='wilson')
                row.update({f'cover{level}':x.mean(),f'lower{level}':ci.low,f'upper{level}':ci.high})
            rows.append(row)
    h=pd.DataFrame(rows);h.to_csv(OUT/'synthetic_summary.csv',index=False)
    pd.DataFrame(pairs).to_csv(OUT/'synthetic_paired.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(9,3.8),sharey=True,layout='constrained')
    for ax,gen in zip(axes,['M0','M1']):
        ax.axhline(.68,color='.4',ls='--')
        for n,(fit,label) in enumerate([('M0','Archived orders'),('M1','Pooled slopes')]):
            v=h[(h.generator==gen)&(h.fitted==fit)]
            ax.errorbar(np.arange(3)+(n-.5)*.12,v.cover68,
                        yerr=[v.cover68-v.lower68,v.upper68-v.cover68],fmt='o',capsize=3,label=label)
        ax.set(xticks=np.arange(3),xticklabels=['421','809','929'],ylim=(0,1),xlabel='LC design (KOI)',
               title=f'Generated with {gen}')
    axes[0].set_ylabel('Density interval coverage (68%)')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncols=2)
    fig.savefig(OUT/'density_recovery.png',dpi=170);plt.close(fig)


def summary():
    h=design_table();recovery()
    h=h.sort_values(['cohort','host']).reset_index(drop=True)
    fig,axs=plt.subplots(1,3,figsize=(10,4.6),sharey=True,layout='constrained')
    for ax,key,title in zip(axs,['n_eff','duration_efficiency','adequate_fraction'],
                             ['Effective depth samples','Duration information retained','Events meeting design rule']):
        for i,r in h.iterrows():
            ax.scatter(r[key],i,c='#22725d' if r.cadence=='SC' else '#ac5428')
        if key=='n_eff':ax.set_xscale('log')
        else:ax.set_xlim(-.03,1.04)
        if key=='adequate_fraction':ax.axvline(.5,ls=':',c='.5')
        ax.set_title(title,fontsize=10)
    axs[0].set_yticks(range(len(h)),[f"{r.host} · {r.cadence} · {r.cohort}" for r in h.itertuples()])
    fig.savefig(OUT/'cadence_information.png',dpi=170);plt.close(fig)

    m=pd.read_csv(OUT/'models.csv');external=pd.read_csv(OUT/'external.csv')
    gaia=pd.read_csv(EXTERNAL/'gaia_screen.csv',dtype={'dr3_source_id':'string'}).set_index('kic')
    imaging=pd.read_csv(EXTERNAL/'imaging_inventory.csv').set_index('kic')
    out=[]
    for r in h[h.cohort=='fresh'].itertuples():
        models=m[m.host==r.host].set_index('model')
        s=models.loc['source'];c=models.loc['circular']
        rec=dict(host=r.host,kic=r.kic,cadence=r.cadence,design_flag=r.design_difficulty,
                 adequate_fraction=r.adequate_fraction,tau_flag=r.unresolved_event_tau)
        for f in ['rhat','ess','fine_ess','fine_shift','computational','conditional_ok','unconditional_ok','qualified','noise_ok',
                  'support_ok','rho025','rho16','rho50','rho84','rho975','cal_oot_sd','cal_lag',
                  'supported_events','held_events','whole_raw_tail','unconditional_raw_tail','unconditional_fold_tail',
                  'unconditional_depth_tail','conditional_raw_tail','conditional_fold_tail','conditional_depth_tail']:
            rec[f]=s.get(f,np.nan)
        if s.computational and c.computational:
            rec['source_minus_circular']=s.rho50-c.rho50
            rec['source_circular_width_ratio']=(s.rho84-s.rho16)/(c.rho84-c.rho16)
        if 'pooled' in models.index:
            p=models.loc['pooled'];rec['pooled_computational']=p.computational;rec['pooled_qualified']=p.qualified
            if p.computational and s.computational:
                rec['pooled_minus_source']=p.rho50-s.rho50
                rec['pooled_source_width_ratio']=(p.rho84-p.rho16)/(s.rho84-s.rho16)
        ext=external[(external.host==r.host)&(external.model=='source')].iloc[0]
        for key in ['eligible','flags','reference','sigma','log_score','crps']:rec['gaia_'+key]=ext.get(key,np.nan)
        rec['gaia_dr3_id']=gaia.loc[r.kic,'dr3_source_id']
        if not ext.eligible and pd.notna(imaging.loc[r.kic,'Nc']):
            rec['gaia_flags']='archived imaging companion count '+str(int(imaging.loc[r.kic,'Nc']))
        flags=[]
        for key,label in [('computational','sampling or integration'),('support_ok','conditional support'),
                          ('noise_ok','early OOT noise')]:
            if not s.get(key,False):flags.append(label)
        if s.computational and s.support_ok and not s.conditional_ok:flags.append('conditional shape or dispersion')
        rec['primary_limitations']=', '.join(flags) or 'none under frozen gates'
        rec['physical_caution']={
            607:'spectroscopic stellar companion; negligible companion mass and archived orbit inadequate',
            254:'activity reported; polluting flux and orbital information conditional',
            791:'historical photometric orbital summary; unit primary flux assumed'
        }[r.host]
        out.append(rec)
    pd.DataFrame(out).to_csv(OUT/'validation.csv',index=False)
    fig,axs=plt.subplots(1,3,figsize=(10.4,4.4),sharey=True,layout='constrained')
    for ax,stat,title in zip(axs,['raw','fold','depth'],['Inner exposures','Folded shape','Event depth']):
        ax.axvspan(.025,.975,color='#edf4ef')
        for i,r in m.iterrows():
            if not r.get('computational'):continue
            x=[r.get(t+'_'+stat+'_tail',np.nan) for t in ['unconditional','conditional']]
            ax.plot(x,[i,i],c='.65');ax.scatter(x[0],i,facecolors='none',edgecolors='#16476a')
            ax.scatter(x[1],i,marker='d',c='#b54e27')
        ax.set(title=title,xlim=(-.06,1.06),xlabel='Predictive upper tail')
    axs[0].set_yticks(range(len(m)),[f"{r.host} {r.model}"+(' *' if not r.computational else '') for r in m.itertuples()])
    fig.suptitle('Open circle: unconditional    Diamond: given out-of-transit data    *: computation failed',fontsize=10)
    fig.savefig(OUT/'fresh_predictive.png',dpi=170);plt.close(fig)

if __name__=='__main__':summary()

