"""Results tables, numerical cross-checks and figures for KOI-98 noise scaling."""
import hashlib
import json
import platform
from importlib.metadata import version
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import binomtest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from koi98_scale import OUT,ROOT,normalized,quantiles
from koi98_scale_oot import summarize,prior_weights

KERNEL=['White','OU','Matérn-3/2']
COLORS=['#52616c','#007d80','#b95130']
def selected(tag,k,image=False):
    name=f'{tag}_N{k}'+('_image' if image else '')+('_shift' if k else '')
    return json.loads((OUT/(name+'.json')).read_text()),np.load(OUT/(name+'.npz'))

def manifest(posteriors):
    from koi98_gp import OUT as archive
    previous=json.loads((archive/'run_manifest.json').read_text())
    paths={ROOT/name for name in previous['sha256']}
    paths.update((archive/'run_manifest.json',OUT/'protocol.md',ROOT/'requirements.lock'))
    paths.update((ROOT/'scripts').glob('koi98_scale*.py'))
    paths.update([ROOT/'scripts/run_koi98_scale.sh',ROOT/'tests/test_koi98_scale.py'])
    sources={}
    for row in posteriors.itertuples():
        if not row.kernel:continue
        label=f'{row.tag}_N{row.kernel}'+('_image' if row.prior=='imaging' else '')
        candidates=[]
        for f in archive.glob(label+'_*.json'):
            if f.stem[len(label)+1:].isdigit():
                info=json.loads(f.read_text())
                candidates.append((info['passed'],info['steps'],f))
        passed,_,src=max(candidates)
        if not passed:raise ValueError(f'unqualified source: {label}')
        sources[label]=str(src.relative_to(ROOT))
        paths.update([src,src.with_suffix('.npz')])
    hashes={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(paths)}
    for name,expected in previous['sha256'].items():
        if hashes[name]!=expected:raise ValueError(f'archived input checksum mismatch: {name}')
    info=dict(platform=platform.platform(),python=platform.python_version(),
              packages={p:version(p) for p in ['numpy','scipy','pandas','emcee','matplotlib','batman-package']},
              archive_sources=sources,sha256=hashes)
    (OUT/'run_manifest.json').write_text(json.dumps(info,indent=2))

def tables():
    rows=[];scores=[]
    for tag,img in [(t,False) for t in ('98_all','98_nodil','98_omit1','98_omit2','98_omit3')]+[('98_all',True)]:
        for k in ([1,2] if img else [0,1,2]):
            j,d=selected(tag,k,img);q=np.array(j['quantiles']);old=j['source_density']
            p=d['physical'].reshape(-1,13);w=normalized(d['logweight'].ravel())
            cv=np.cov(p.T,aweights=w);corr=lambda i,h:cv[i,h]/np.sqrt(cv[i,i]*cv[h,h])
            row=dict(tag=tag,kernel=k,prior='imaging' if img else 'unity' if tag=='98_nodil' else 'contrast',
                     rho_fix=old[2],fix16=old[1],fix84=old[3],fixed025=old[0],fixed975=old[4],
                     rho=q[0,2],lo68=q[0,1],hi68=q[0,3],lo95=q[0,0],hi95=q[0,4],
                     frac68=(q[0,3]-q[0,1])/(2*q[0,2]),width_ratio=(q[0,3]-q[0,1])/(old[3]-old[1]),
                     paired_shift=j['paired_rho_delta'][2],paired_se=j['paired_delta_mcse'][2],
                     median_mcse=j['free_mcse'][2],rhat_source=j['source_rhat'],min_ess_source=j['source_min_ess'],
                     ess=j['weight_ess'],w_max=j['max_weight'],chain_median_range=np.ptp(j['chain_density_medians']),
                     corr_s_rho=corr(12,0),corr_s_a=corr(12,10) if k else np.nan,
                     corr_a_tau=corr(10,11) if k else np.nan,corr_s_tau=corr(12,11) if k else np.nan)
            for i,n in [(8,'fraction'),(9,'sd'),(10,'a'),(11,'tau'),(12,'s')]:
                for suffix,v in zip(['025','16','50','84','975'],q[i]):row[n+suffix]=v if k or i not in (10,11) else np.nan
            if k:
                alt=json.loads((OUT/(j['label']+'.json')).read_text())
                row['unshifted_rho']=alt['quantiles'][0][2]
                row['unshifted_ess']=alt['weight_ess']
            rows.append(row)
            if 'omit' in tag:
                # p(test|train)=Z(all)/Z(train). The free/fixed predictive
                # ratio can be checked using separate full and train evidence ratios.
                ja,all_data=selected('98_all',k)
                def logbf(z):return logsumexp(z)-np.log(z.size)
                def batches(lw):return [logbf(sub) for ch in lw for sub in np.array_split(ch,8)]
                a=all_data['logweight'];b=d['logweight']
                bf=logbf(a)-logbf(b)
                mcse=np.sqrt(np.var(batches(a),ddof=1)/32+np.var(batches(b),ddof=1)/32)
                scores.append(dict(block=int(tag[-1]),kernel=k,fixed_score=j['fixed_score'],free_score=j['free_score'],
                    direct_delta=j['delta_score'],direct_batch_se=j['delta_score_batch_se'],
                    evidence_delta=bf,evidence_mcse=mcse,free_score_ess=j['free_score_ess'],fixed_score_ess=j['fixed_score_ess']))
    p=pd.DataFrame(rows);p.to_csv(OUT/'posteriors.csv',index=False)
    pp=pd.concat([pd.read_csv(OUT/f'ppc_98_omit{block}_N{k}.csv')
                  for block in (1,2,3) for k in (0,1,2)],ignore_index=True)
    score=pd.DataFrame(scores)
    pp.merge(score,on=['block','kernel']).to_csv(OUT/'quarter_validation.csv',index=False)
    sim=pd.concat([pd.read_csv(OUT/f'synthetic_N{k}.csv') for k in (1,2)])
    synth=[]
    for (k,reg,prior,param),g in sim.groupby(['kernel','regime','prior','param']):
        r=dict(kernel=k,regime=reg,prior=prior,param=param,truth=g.truth.iloc[0],n=len(g),
               median=g['median'].median(),mean_error=(g['median']-g.truth).mean(),width=(g.hi68-g.lo68).median(),corr_sa=g.corr_sa.median())
        for lev in (68,95):
            hits=int(((g.truth>=g[f'lo{lev}'])&(g.truth<=g[f'hi{lev}'])).sum())
            ci=binomtest(hits,len(g)).proportion_ci()
            r.update({f'hits{lev}':hits,f'coverage{lev}':hits/len(g),f'coverage{lev}_lo':ci.low,f'coverage{lev}_hi':ci.high})
        synth.append(r)
    s=pd.DataFrame(synth);s.to_csv(OUT/'synthetic_recovery.csv',index=False)
    fine=pd.concat([pd.read_csv(OUT/f'synthetic_N{k}_fine.csv') for k in (1,2)])
    paired=fine.merge(sim,on=['kernel','regime','case','prior','param'],suffixes=('_fine',''))
    paired['delta_median']=paired.median_fine-paired['median']
    paired['delta_over_halfwidth']=paired.delta_median/((paired.hi68-paired.lo68)/2)
    paired.to_csv(OUT/'synthetic_grid_check.csv',index=False)
    return p,pp,s,score

def direct_diagnostics():
    from koi97_ablate import diagnostics
    from koi98_window_mcmc import NAMES
    rows=[]
    for label in ['direct_ou','direct_ou_image']:
        p=np.load(OUT/(label+'.npz'))['physical']
        rh,ess=diagnostics(p)
        for i,name in enumerate(NAMES+['a_ppm','tau_min','s']):
            q=np.quantile(p[:,:,i],[.025,.16,.50,.84,.975])
            row=dict(label=label,param=name,rhat=rh[i],ess=ess[i],
                     lo95=q[0],lo68=q[1],median=q[2],hi68=q[3],hi95=q[4])
            for chain,values in enumerate(p[:,:,i],1):
                row[f'chain{chain}_median']=np.median(values)
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/'direct_chains.csv',index=False)

def full_prior_check():
    rows=[]
    for k in (1,2):
        _,d=selected('98_all',k)
        p=d['physical'].reshape(-1,13)
        for prior,w in prior_weights(p[:,[12,10,11]],d['logweight'].ravel()).items():
            q=quantiles(p[:,0],w)
            rows.append(dict(kernel=k,prior=prior,ess=1/(w@w),lo95=q[0],
                             lo68=q[1],median=q[2],hi68=q[3],hi95=q[4]))
    pd.DataFrame(rows).to_csv(OUT/'full_prior_sensitivity.csv',index=False)

def figures(p,pp,s,score):
    fig,axes=plt.subplots(2,3,figsize=(9.4,5.6),layout='constrained')
    for k in (1,2):
        d=np.load(OUT/f'oot_N{k}.npz');v=d['physical'];w=normalized(d['logweight'])
        for ax,(i,j) in zip(axes[k-1],[(0,1),(1,2),(0,2)]):
            ax.hexbin(v[:,i],v[:,j],C=w,reduce_C_function=np.sum,gridsize=27,cmap='Blues',mincnt=1)
            q,c=summarize(v,w);names=['Formal error multiplier','GP amplitude (ppm)','GP scale (min)']
            ax.set(xlim=(q[i,0]-(q[i,3]-q[i,1]),q[i,4]+q[i,3]-q[i,1]),ylim=(q[j,0]-(q[j,3]-q[j,1]),q[j,4]+q[j,3]-q[j,1]),xlabel=names[i],ylabel=names[j],title=f'{KERNEL[k]}   r = {c[i,j]:+.2f}')
    fig.savefig(OUT/'oot_identifiability.png',dpi=165);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(8,3.6),layout='constrained')
    for ax,tag in zip(axes,['98_all','98_nodil']):
        for k in range(3):
            z=p[(p.tag==tag)&(p.kernel==k)&(p.prior!='imaging')].iloc[0]
            for off,c,interval in [(-.10,'#81929d',[z.fixed025,z.fix16,z.rho_fix,z.fix84,z.fixed975]),(.10,COLORS[k],[z.lo95,z.lo68,z.rho,z.hi68,z.hi95])]:
                a,b,m,d,e=interval;y=k+off
                ax.hlines(y,a,e,color=c,lw=1);ax.hlines(y,b,d,color=c,lw=4);ax.plot(m,y,'o',color=c,ms=4)
        ax.set(yticks=[0,1,2],yticklabels=KERNEL,xlabel='Stellar density (kg/m³)',title='Measured contrast' if tag=='98_all' else 'Single light source')
        ax.invert_yaxis()
    fig.suptitle('Fixed scale (grey) and inferred scale (colour), 68% and 95% intervals')
    fig.savefig(OUT/'density_robustness.png',dpi=165);plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(10,5.6),layout='constrained')
    for k in (1,2):
        for ax,metric,title in zip(axes[k-1],['scatter','lag1','rms'],['OOT scatter / formal σ','OOT lag-1 correlation','Folded residual RMS (ppm)']):
            for r in pp[pp.kernel==k].itertuples():
                pos=r.block+(.09 if r.free else -.09);color=COLORS[k] if r.free else '#82949c'
                ax.vlines(pos,getattr(r,metric+'_lo'),getattr(r,metric+'_hi'),lw=4,color=color,alpha=.65)
                ax.plot(pos,getattr(r,metric),'o',ms=4,color=color)
            ax.set(xticks=[1,2,3],xticklabels=['Q3–6','Q7–9','Q10–13'],title=f'{KERNEL[k]} · {title}')
    fig.suptitle('Observations (dots) and 95% predictive intervals. Grey uses fixed scale.')
    fig.savefig(OUT/'quarter_checks.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(9,5),layout='constrained')
    for k in (1,2):
        d=np.load(OUT/f'synthetic_examples_N{k}.npz')
        for ax,reg,true in zip(axes[k-1],['resolved','near_cadence','low_amplitude'],[80,80,10]):
            v=d[reg];ax.hexbin(v[:,0],v[:,1],gridsize=35,mincnt=1,cmap='Blues')
            ax.plot(.96,true,'x',color='darkorange',ms=8);ax.set(title=f'{KERNEL[k]} · '+reg.replace('_',' '),xlabel='Formal error multiplier',ylabel='GP amplitude (ppm)')
    fig.suptitle('First preassigned realization per regime. Cross marks injected values.')
    fig.savefig(OUT/'synthetic_identifiability.png',dpi=160);plt.close(fig)

if __name__=='__main__':
    output=tables()
    figures(*output)
    manifest(output[0])
    full_prior_check()
    direct_diagnostics()

