"""Assemble physical posterior intervals, predictive comparisons and figures."""
import json
import hashlib
import platform
from importlib.metadata import version
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from koi98_gp import ROOT,OUT
from koi98_window import OUT as WHITE,LEVELS
from koi98_window_validate import samples
from koi98_gp_prediction import chain
from koi98_window_mcmc import NAMES

KERNEL=['White','OU','Matérn-3/2']
COLORS=['#535861','#007783','#b24e29']

def posterior():
    rows=[];corr=[];unc=[]
    def record(tag,kernel,prior,info,p):
        flat=p.reshape(-1,p.shape[-1]);q=np.quantile(flat,LEVELS,axis=0)
        x=dict(tag=tag,kernel=kernel,dilution=prior,median=q[2,0],lo68=q[1,0],hi68=q[3,0],lo95=q[0,0],hi95=q[4,0],
               frac68=(q[3,0]-q[1,0])/(2*q[2,0]),rhat=info['max_rhat'],min_ess=info['min_ess'],rho_ess=info['rho_ess'],
               seconds=info['seconds'],seed=info['seed'],passed=info['passed'],retained_per_chain=p.shape[1])
        for col,name in [(8,'fraction'),(9,'depth_sd')]+([(10,'amp_ppm'),(11,'scale_min')] if kernel else []):
            x.update({name+s:q[i,col] for i,s in [(1,'16'),(2,'50'),(3,'84')]})
        if kernel:
            pilot=OUT/f"{info['label']}_1500.json"
            x['pilot_seconds']=json.loads(pilot.read_text())['seconds'] if pilot.exists() else np.nan
        rows.append(x)
        batches=[a[:,0] for ch in p for a in np.array_split(ch,4)]
        qq=np.array([np.quantile(a,LEVELS) for a in batches])
        unc.append(dict(tag=tag,kernel=kernel,dilution=prior,blocks=len(qq),block_length=len(batches[0]),
            median_mcse=qq[:,2].std(ddof=1)/4,halfwidth_mcse=((qq[:,3]-qq[:,1])/2).std(ddof=1)/4,
            p025_mcse=qq[:,0].std(ddof=1)/4,p975_mcse=qq[:,4].std(ddof=1)/4))
        active=np.ptp(flat,axis=0)>0
        names=[*NAMES,*(['amp_ppm','scale_min'] if kernel else [])]
        for j in np.flatnonzero(active):
            corr.append(dict(tag=tag,kernel=kernel,dilution=prior,pair='rho__'+names[j],pearson=np.corrcoef(flat[:,0],flat[:,j])[0,1]))
        corr.append(dict(tag=tag,kernel=kernel,dilution=prior,pair='rho__eccentricity',pearson=np.corrcoef(flat[:,0],np.hypot(flat[:,5],flat[:,6]))[0,1]))
    for tag in ['98_all','98_omit1','98_omit2','98_omit3','98_nodil']:
        prior='unity' if tag=='98_nodil' else 'contrast'
        i,_,p=samples(tag);record(tag,0,prior,i,p)
        for kernel in (1,2):
            info,c=chain(f'{tag}_N{kernel}');record(tag,kernel,prior,info,c['physical'])
    for kernel in (1,2):
        info,c=chain(f'98_all_N{kernel}_image');record('98_all',kernel,'imaging',info,c['physical'])
    df=pd.DataFrame(rows);df.to_csv(OUT/'posteriors.csv',index=False)
    pd.DataFrame(unc).to_csv(OUT/'quantile_mcse.csv',index=False)
    pd.DataFrame(corr).to_csv(OUT/'rho_correlations.csv',index=False)
    return df

def scores():
    rows=[]
    for block in range(1,4):
        tag=f'98_omit{block}';base=json.loads((WHITE/f'predictions_{tag}.json').read_text())
        rows.append(dict(block=block,kernel=0,score=base['joint_log_score'],gain=0.,chain_range=base['chain_log_score_spread'],
            event_gain=0.,points=base['n_points'],depth_p=base['depth_tail_probability'],lag1=base['oot_lag1_obs'][1],
            lag1lo=base['oot_lag1_rep'][0],lag1hi=base['oot_lag1_rep'][-1],oot_sd=base['oot_std_obs'][1],oot_lo=base['oot_std_rep'][0],oot_hi=base['oot_std_rep'][-1],
            rms=base['fold_rms_ppm'],rmslo=base['fold_rms_rep_ppm'][0],rmshi=base['fold_rms_rep_ppm'][-1],rms_tail=base['fold_rms_upper']))
        for k in (1,2):
            j=json.loads((OUT/f'predict_{tag}_N{k}.json').read_text())
            info,_=chain(f'{tag}_N{k}')
            if j['chain_seed']!=info['seed'] or j.get('chain_steps')!=info['steps']:raise RuntimeError('stale predictions '+tag)
            rows.append(dict(block=block,kernel=k,score=j['joint_log_score'],gain=j['delta_N0'],chain_range=j['chain_score_spread'],weight_ess=j['score_weight_ess'],
                event_gain=j['sum_event_log_scores']-base['sum_event_log_scores'],points=base['n_points'],depth_p=j['depth_p'],lag1=j['lag1_obs'],lag1lo=j['lag1_rep'][0],lag1hi=j['lag1_rep'][-1],
                oot_sd=j['oot_sd_obs'],oot_lo=j['oot_sd_rep'][0],oot_hi=j['oot_sd_rep'][-1],rms=j['fold_rms_obs'],rmslo=j['fold_rms_rep'][0],rmshi=j['fold_rms_rep'][-1],rms_tail=j['fold_tail']))
    df=pd.DataFrame(rows);df.to_csv(OUT/'quarter_scores.csv',index=False);return df

def figures(post,score):
    df=pd.read_csv(OUT/'acf_events.csv');agg=pd.read_csv(OUT/'acf_quarters.csv')
    fig,(ax,bx)=plt.subplots(1,2,figsize=(9,3.7),layout='constrained')
    for q,g in agg.groupby('quarter'):
        ax.plot(g.lag*.9808,g.acf,lw=1,alpha=.5)
    lags=sorted(df.lag.unique());rng=np.random.default_rng(98303)
    vals=[]
    for lag in lags:
        z=df[df.lag==lag];m=z[['prod','left','right']].to_numpy()
        v=m[rng.integers(len(m),size=(800,len(m)))].sum(1)
        vals.append(np.quantile(v[:,0]/np.sqrt(v[:,1]*v[:,2]),[.025,.5,.975]))
    t=np.array(lags)*.9808;v=np.array(vals);ax.fill_between(t,v[:,0],v[:,2],color='black',alpha=.15);ax.plot(t,v[:,1],color='black',label='Pooled (event bootstrap)')
    ax.axhline(0,color='.5',lw=.7);ax.set(xlabel='Lag (min)',ylabel='OOT residual correlation',title='Eleven quarter profiles');ax.legend(fontsize=8)
    vals=[g.acf for _,g in df[df.lag==1].groupby('quarter')]
    bx.boxplot(vals,tick_labels=list(range(3,14)),showfliers=True,flierprops={'markersize':2})
    bx.axhline(0,color='.5',lw=.7);bx.set(xlabel='Kepler quarter',ylabel='Event lag-1 correlation',title='Within-quarter event variation')
    fig.savefig(OUT/'acf.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(10.3,3.4),layout='constrained')
    for a,(col,lo,hi,title) in zip(axes,[('lag1','lag1lo','lag1hi','OOT lag-1 correlation'),
            ('oot_sd','oot_lo','oot_hi','OOT scatter / formal σ'),('rms','rmslo','rmshi','Folded residual RMS (ppm)')]):
        for row in score.itertuples():
            pos=row.block+(row.kernel-1)*.19
            a.vlines(pos,getattr(row,lo),getattr(row,hi),color=COLORS[row.kernel],lw=4,alpha=.45)
            a.plot(pos,getattr(row,col),'o',color=COLORS[row.kernel],ms=4,label=KERNEL[row.kernel] if row.block==1 else None)
        a.set(xticks=[1,2,3],xticklabels=['Q3–6','Q7–9','Q10–13'],title=title,xlabel='Held-out quarters')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside upper center',ncol=3,fontsize=8,title='Observations (dots) and 95% predictive intervals (bars)');fig.savefig(OUT/'predictive_checks.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(3,1,figsize=(8,7),layout='constrained',sharex=True)
    for b,ax in enumerate(axes,1):
        for k in (1,2):
            d=np.load(OUT/f'predict_98_omit{b}_N{k}.npz');h=(d['edges'][:-1]+d['edges'][1:])*12
            band=np.quantile(d['rep'],[.025,.975],axis=0)
            ax.plot(h,band[0],color=COLORS[k],lw=.8);ax.plot(h,band[1],color=COLORS[k],lw=.8,label=KERNEL[k]+' pointwise 95%')
        ax.plot(h,d['obs'].mean(0),'.-',color='black',ms=3,lw=.8,label='Held-out fold')
        ax.set(ylabel='Residual (ppm)',title=['Q3–Q6','Q7–Q9','Q10–Q13'][b-1])
    axes[0].legend(ncol=3,fontsize=8);axes[-1].set_xlabel('Hours from predicted transit center')
    fig.savefig(OUT/'heldout_phase.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4.4),layout='constrained')
    groups=[('98_all','contrast','Measured ΔKp'),('98_all','imaging','Imaging factor'),('98_nodil','unity','No dilution')]
    alt=json.loads((OUT/'white_imaging.json').read_text())['quantiles'][0]
    for k in range(3):
        for j,(tag,pr,name) in enumerate(groups):
            if k==0 and pr=='imaging':lo,l,med,h,hi=alt
            else:
                a=post[(post.tag==tag)&(post.kernel==k)&(post.dilution==pr)].iloc[0];lo,l,med,h,hi=a.lo95,a.lo68,a['median'],a.hi68,a.hi95
            y=j+(k-1)*.20;ax.hlines(y,lo,hi,color=COLORS[k],lw=1);ax.hlines(y,l,h,color=COLORS[k],lw=3)
            ax.plot(med,y,'o',color=COLORS[k],ms=4,label=KERNEL[k] if j==0 else None)
    ax.axvspan(210,238,alpha=.13,color='brown',label='External seismic ±1σ');ax.set(yticks=range(3),yticklabels=[g[2] for g in groups],xlabel='Stellar density (kg/m³)')
    ax.invert_yaxis();fig.legend(*ax.get_legend_handles_labels(),loc='outside upper center',ncol=4,fontsize=8,title='Thin and thick lines span the 95% and 68% intervals');fig.savefig(OUT/'density_dilution.png',dpi=170);plt.close(fig)

def coverage_figure():
    d=pd.read_csv(OUT/'synthetic_summary.csv')
    fig,axes=plt.subplots(1,2,figsize=(8.2,3.5),layout='constrained')
    for ax,level in zip(axes,(68,95)):
        ax.axhline(level/100,color='0.4',ls='--',lw=1)
        for pos,(truth,fit) in enumerate([(1,0),(1,1),(2,0),(2,2)]):
            row=d[(d.param=='rho')&(d.truth_kernel==truth)&(d.infer_kernel==fit)].iloc[0]
            y=row[f'coverage{level}'];lo=row[f'lower{level}'];hi=row[f'upper{level}']
            ax.errorbar(pos,y,[[y-lo],[hi-y]],fmt='o',capsize=3,color=COLORS[fit])
        ax.set(title=f'{level}% density interval',ylabel='Coverage (exact binomial 95% CI)',xticks=range(4),
               xticklabels=['OU / N0','OU / N1','M32 / N0','M32 / N2'],xlabel='Injected / fitted noise')
        ax.tick_params(axis='x',labelsize=8)
    fig.savefig(OUT/'synthetic_coverage.png',dpi=165);plt.close(fig)

def manifest():
    design=json.loads((WHITE/'design.json').read_text())
    files=[WHITE/'data_98.npz',ROOT/'results/stellar_validation/physics_98.json',
           ROOT/'results/stellar_validation/imaging_companions.csv',OUT/'protocol.md']
    for tag in ['98_all','98_nodil','98_omit1','98_omit2','98_omit3']:
        info=json.loads((WHITE/f'run_{tag}.json').read_text())
        files.append(WHITE/f"{tag}_{info['steps']}.npz")
    record=dict(platform=platform.platform(),architecture=platform.machine(),python=platform.python_version(),
        packages={name:version(name) for name in ['numpy','scipy','batman-package','emcee','pandas','matplotlib']},
        source_fits=design['member'],source_fits_sha256=design['sha256'],
        sha256={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    (OUT/'run_manifest.json').write_text(json.dumps(record,indent=2))
def main():
    manifest()
    figures(posterior(),scores())
    coverage_figure()
if __name__=='__main__':main()

