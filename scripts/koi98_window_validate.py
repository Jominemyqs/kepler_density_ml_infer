"""Held-out event scores, white-noise diagnostics, and reference comparisons."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import chi2
from koi98_window import Window,OUT,ROOT,LEVELS,BLOCKS
from koi98_window_mcmc import Target,NAMES
from koi97_event_noise import EventNoise,Events,gaussian_window
from koi97_models import Transit
from stellar_scoring import external

def samples(tag):
    info=json.loads((OUT/f'run_{tag}.json').read_text())
    with np.load(OUT/f"{tag}_{info['steps']}.npz") as f:
        return info,f['x'],f['physical']

def logmean(a,axis=0):
    return logsumexp(a,axis=axis)-np.log(a.shape[axis])

def whitened_residual_stats(z,loadings,mask,adjacent):
    residual=z-loadings@np.linalg.solve(np.eye(loadings.shape[1])+loadings.T@loadings,loadings.T@z)
    oot=residual[mask]
    return np.array([len(oot),oot@oot,adjacent.sum(),residual[:-1][adjacent]@residual[1:][adjacent],
                     np.sum(residual[:-1][adjacent]**2),np.sum(residual[1:][adjacent]**2)])

def diagnostic(stat):
    n,rss,pairs,lag,left,right=stat
    return np.sqrt(rss/n),lag/np.sqrt(left*right)

def evaluate_holdout(tag,replicates=160):
    info,x,_=samples(tag); target=Target(tag);m=target.model;held=~target.mask
    ids=np.flatnonzero(held)
    # Every quarter of this block is predicted by the fit to its complement.
    rng=np.random.default_rng(15683+sum(map(ord,tag)))
    scores=[];depth_p=[];quarter_p=[];per_event=[];noise=[]
    quarters=m.data['quarter'][ids]
    distinct=np.unique(quarters)
    quarter_means=[]
    pred_curves=[];obs_curves=[];rep_curves=[]
    edges=np.linspace(-m.data['width'],m.data['width'],85)
    sel=[np.where(m.event==j)[0] for j in ids]
    dt=m.data['DT']; sigma=m.data['FLUX_ERR']
    design=[np.polynomial.polynomial.polyvander(m.u[k],m.data['order'][j]) for k,j in zip(sel,ids)]
    inside=np.abs(dt)<=.75*m.fit.row['NEA_DURATION_HR']/24
    # OOT points used for a conditional baseline prediction; same operator on replicas.
    bin_id=np.clip(np.searchsorted(edges,dt,side='right')-1,0,len(edges)-2)
    fold_w=np.bincount(bin_id[held[m.event]],weights=m.w[held[m.event]],minlength=len(edges)-1)
    for chain in x:
        logs=[]
        for t in rng.choice(len(chain),192,replace=False):
            v,p,_=target.decode(chain[t]);grid=m.grid(v,p[8]);stats=m.terms(grid);sd=p[-1]
            event=m.likelihood(stats,sd)[held]-.5*m.norm[held];logs.append(event)
            a,g=stats[1][held],stats[2][held]
            zi=a/np.sqrt(g*(1+sd**2*g))
            depth_p.append(chi2.sf(zi@zi,len(zi)));per_event.append(np.c_[a/g,1/np.sqrt(g),zi])
            weights=g/(1+sd**2*g)
            qw=np.array([weights[quarters==q].sum() for q in distinct])
            qm=np.array([np.sum((weights*a/g)[quarters==q]) for q in distinct])/qw
            hetero=qw@((qm-np.average(qm,weights=qw))**2)
            quarter_p.append(chi2.sf(hetero,len(distinct)-1));quarter_means.append(qm)
            if len(logs)>replicates//4:continue
            f=1+np.interp(dt,m.t,grid)
            obs_stats=np.zeros(6);rep_stats=np.zeros(6)
            normal=np.zeros(len(edges)-1);sim=np.zeros_like(normal);shape=np.zeros_like(normal)
            for k,B in zip(sel,design):
                s=sigma[k];model=f[k];z=(m.data['FLUX'][k]-model)/s
                A=np.column_stack([.05*B*model[:,None]/s[:,None],sd*(model-1)/s])
                eps=A@rng.normal(size=A.shape[1])+rng.normal(size=len(k))
                oot=~inside[k];adj=oot[1:]&oot[:-1]&(np.diff(dt[k])<1.5*58.8488/86400)
                obs_stats+=whitened_residual_stats(z,A,oot,adj)
                rep_stats+=whitened_residual_stats(eps,A,oot,adj)
                # Condition the raw OOT data on the model to predict all phases.
                ao=A[oot];V=np.linalg.inv(np.eye(A.shape[1])+ao.T@ao)
                for out,res in ((normal,z),(sim,eps)):
                    r=(res-A@(V@(ao.T@res[oot])))*s
                    out+=np.bincount(bin_id[k],weights=r*m.w[k],minlength=len(out))
                shape+=np.bincount(bin_id[k],weights=(model-1)*m.w[k],minlength=len(shape))
            noise.append([*diagnostic(obs_stats),*diagnostic(rep_stats)])
            obs_curves.append(normal/fold_w);rep_curves.append(sim/fold_w);pred_curves.append(shape/fold_w)
        scores.append(logs)
    logs=np.array(scores);flat=logs.reshape(-1,len(ids)); block=logs.sum(-1)
    depth=np.median(per_event,axis=0);noise=np.array(noise)
    for_draw=lambda a:np.quantile(a,[.025,.5,.975]).tolist()
    out=dict(tag=tag,passed=info['passed'],quarters=sorted(set(m.data['quarter'][ids].tolist())),n_epochs=len(ids),
        n_points=int(sum(map(len,sel))),joint_log_score=float(logmean(block.ravel())),chain_log_score_spread=float(np.ptp(logmean(block,1))),
        sum_event_log_scores=float(logmean(flat).sum()),depth_tail_probability=float(np.mean(depth_p)),
        oot_std_obs=for_draw(noise[:,0]),oot_std_rep=for_draw(noise[:,2]),oot_lag1_obs=for_draw(noise[:,1]),
        oot_lag1_rep=for_draw(noise[:,3]),oot_lag1_upper=float(np.mean(noise[:,3]>=noise[:,1])),
        depth_rms_z=float(np.sqrt(np.mean(depth[:,2]**2))),quarter_heterogeneity_p=float(np.mean(quarter_p)),
        quarter_mean_offsets=np.median(quarter_means,axis=0).tolist())
    obs_curves=np.array(obs_curves);rep_curves=np.array(rep_curves)
    out['fold_rms_ppm']=float(np.sqrt(np.mean(obs_curves.mean(0)**2))*1e6)
    out['fold_rms_rep_ppm']=for_draw(np.sqrt((rep_curves**2).mean(1))*1e6)
    out['fold_rms_upper']=float(np.mean((rep_curves**2).mean(1)>=(obs_curves**2).mean(1)))
    np.savez_compressed(OUT/f'ppc_{tag}.npz',edges=edges,residual=obs_curves,replicate=rep_curves,mean_transit=pred_curves,noise=noise)
    events=pd.DataFrame(dict(epoch=m.data['epoch'][ids],quarter=m.data['quarter'][ids],mode=tag,
        log_score=logmean(flat),relative_depth_offset=depth[:,0],measurement_error=depth[:,1],standardized_depth=depth[:,2]))
    return out,events

def cached_holdout(tag):
    info=json.loads((OUT/f'run_{tag}.json').read_text())
    meta=OUT/f'predictions_{tag}.json'
    rows=OUT/f'predictions_{tag}.csv'
    if meta.exists() and rows.exists():
        saved=json.loads(meta.read_text())
        if saved.get('mcmc_seed')==info['seed'] and 'quarter_heterogeneity_p' in saved:return saved,pd.read_csv(rows)
    out,events=evaluate_holdout(tag)
    out['mcmc_seed']=info['seed']
    events.to_csv(rows,index=False)
    meta.write_text(json.dumps(out,indent=2))
    return out,events

def parity():
    _,x,p=samples('97_check')
    archived=np.load(ROOT/'results/koi97_model_diagnostics/event_noise_chain.npz')['chain']
    ref=EventNoise(Events());m=Window(97,False,legacy_grid=True)
    diff=[]
    for j in np.linspace(0,archived.shape[1]-1,8,dtype=int):
        v=archived[j%4,j,:9]
        diff.append(-2*m.likelihood(m.terms(m.grid(v[:8],1)),np.exp(v[-1])).sum()-ref.evaluate(v))
    return dict(max_abs_objective_error=float(max(abs(np.array(diff)))),
        archived_rho=np.quantile(archived[:,:,-1],LEVELS).tolist(),recomputed_rho=np.quantile(p[:,:,0],LEVELS).tolist(),
        archived_sd=np.quantile(np.exp(archived[:,:,8]),LEVELS).tolist(),recomputed_sd=np.quantile(p[:,:,-1],LEVELS).tolist())

def numerical():
    _,x,p=samples('98_all');target=Target('98_all');m=target.model
    direct=Transit(m.fit.row,m.data['DT']);direct.density_bounds=(0,6)
    out=[]
    for x0 in x.reshape(-1,x.shape[-1])[::max(1,x.size//x.shape[-1]//16)]:
        v,p,_=target.decode(x0);exact=1+p[8]*(direct.evaluate(m.fit.names,v)-1)
        grid=m.grid(v,p[8]);approx=1+np.interp(m.data['DT'],m.t,grid)
        total=0.
        for j in range(m.n):
            k=m.event==j;f=exact[k];s=m.data['FLUX_ERR'][k]
            B=np.polynomial.polynomial.polyvander(m.u[k],m.data['order'][j])*f[:,None]/s[:,None]
            total+=gaussian_window((m.data['FLUX'][k]-f)/s,B,(f-1)/s,p[-1])[0]
        out.append(dict(rho=p[0],max_flux_ppm=max(abs(exact-approx))*1e6,
                        exact_minus_grid_loglike=-.5*total-m.likelihood(m.terms(grid),p[-1]).sum()))
    return pd.DataFrame(out)

def figures():
    fig,axes=plt.subplots(3,1,figsize=(8,8),sharex=True,layout='constrained')
    for j,ax in enumerate(axes,1):
        f=np.load(OUT/f'ppc_98_omit{j}.npz');h=(f['edges'][:-1]+f['edges'][1:])*12
        lo,hi=np.quantile(f['replicate']*1e6,[.025,.975],axis=0)
        ax.fill_between(h,lo,hi,color='0.85',label='Pointwise 95% predictive residual')
        ax.plot(h,np.mean(f['residual'],0)*1e6,'.-',ms=3,lw=.8,color='#175675',label='Held-out residual')
        ax.axhline(0,color='.3',lw=.6);ax.set(ylabel='Residual (ppm)',title=f'Held-out Q{BLOCKS[j-1][0]}–Q{BLOCKS[j-1][-1]}')
    axes[0].legend(fontsize=8);axes[-1].set_xlabel('Hours from catalog transit center')
    fig.savefig(OUT/'heldout_events.png',dpi=155);plt.close(fig)
    _,_,p=samples('98_all');x=p.reshape(-1,10)[::3];x=x[:,[0,6,1,2,8,9]];x[:,-1]*=100
    labels=['ρ (kg/m³)','e sin ω','b','Rp/R★','host fraction','depth SD (%)']
    fig,aa=plt.subplots(6,6,figsize=(10,10),layout='constrained')
    for j in range(6):
        for k in range(6):
            ax=aa[j,k]
            if k>j:ax.set_visible(False);continue
            if j==k:ax.hist(x[:,k],bins=32,color='#315b75')
            else:ax.hexbin(x[:,k],x[:,j],gridsize=28,mincnt=1,cmap='Blues')
            if j==5:ax.set_xlabel(labels[k],fontsize=8)
            if k==0 and j:ax.set_ylabel(labels[j],fontsize=8)
            ax.tick_params(labelsize=6,labelbottom=j==5,labelleft=k==0 and j!=0)
    fig.savefig(OUT/'joint_posterior.png',dpi=160);plt.close(fig)

def stability(table):
    previous=pd.read_csv(ROOT/'results/stellar_validation/posterior_models.csv')
    base=previous[(previous.koi==98)&(previous['mode']=='blend_eclipse')].iloc[0]
    width=(base.q84-base.q16)/2
    rows=[]
    for record in table.itertuples():
        if not record.tag.startswith('98_'):continue
        shift=(record.rho-base['median'])/width
        ratio=(record.q84-record.q16)/(2*width)
        rows.append(dict(tag=record.tag,folded_rho=base['median'],median_delta=record.rho-base['median'],
                    delta_over_folded_halfwidth=shift,width_ratio=ratio,within_descriptive_range=abs(shift)<=.5 and .8<=ratio<=1.25))
    pd.DataFrame(rows).to_csv(OUT/'density_stability.csv',index=False)
    fig,ax=plt.subplots(figsize=(7.6,4.4),layout='constrained')
    labels=['Folded, 82 events']; intervals=[[base.q025,base.q16,base['median'],base.q84,base.q975]]
    choices=[('98_same82','Full window, same 82'),('98_all','Full window, all 132'),
             ('98_zero','Fixed event depth'),('98_nodil','Single light source'),
             ('98_omit1','Exclude Q3–Q6'),('98_omit2','Exclude Q7–Q9'),('98_omit3','Exclude Q10–Q13')]
    for tag,label in choices:
        row=table.loc[table.tag==tag].iloc[0]
        labels.append(label+('' if row.passed else ' (mixing flag)'))
        intervals.append([row.q025,row.q16,row.rho,row.q84,row.q975])
    ax.axvspan(210,238,color='tan',alpha=.35,label='Asteroseismology: 224 ± 14')
    for j,(low,l,mid,h,high) in enumerate(intervals):
        ax.plot([low,high],[j,j],lw=.8,color='steelblue');ax.plot([l,h],[j,j],lw=3,color='steelblue')
        ax.plot(mid,j,'o',ms=4,color='#163b55')
    ax.set(yticks=range(len(labels)),yticklabels=labels,xlabel='Stellar density (kg/m³)')
    ax.invert_yaxis();ax.legend(fontsize=8);fig.savefig(OUT/'density_stability.png',dpi=170);plt.close(fig)
    info,_,p=samples('98_all')
    r=p.reshape(-1,10)
    pd.DataFrame(np.corrcoef(r.T),index=NAMES,columns=NAMES).to_csv(OUT/'physical_correlations.csv')
    audit=pd.read_csv(ROOT/'data/catalog/current_data_audit.csv')
    row=audit.loc[(audit.koi=='K00098.01') & (audit.kic==10264660)].iloc[0]
    scores=[]
    for tag in ['98_all','98_zero','98_nodil','98_same82']:
        _,_,sample=samples(tag)
        scores.append(dict(tag=tag,**external(sample[:,:,0],1000*row.huber_rho,1000*row.huber_e_rho,np.random.default_rng(9803))))
    pd.DataFrame(scores).to_csv(OUT/'seismic_prediction.csv',index=False)

def main():
    table=[]
    for path in sorted(OUT.glob('run_*.json')):
        info=json.loads(path.read_text());ci=info['quantiles']
        table.append(dict(tag=info['tag'],events=info['epochs'],points=info['points'],q025=ci[0][0],q16=ci[0][1],
            rho=ci[0][2],q84=ci[0][3],q975=ci[0][4],depth16=ci[-1][1],depth=ci[-1][2],depth84=ci[-1][3],
            hostflux=ci[8][2],rhat=info['max_rhat'],min_ess=info['min_ess'],rho_ess=info['rho_ess'],passed=info['passed']))
    table=pd.DataFrame(table);table.to_csv(OUT/'posteriors.csv',index=False)
    results=[];events=[]
    for j in range(1,4):
        for suffix in ('','_zero'):
            out,each=cached_holdout(f'98_omit{j}{suffix}');results.append(out);events.append(each)
    (OUT/'block_predictions.json').write_text(json.dumps(results,indent=2))
    pd.concat(events).to_csv(OUT/'event_predictions.csv',index=False)
    (OUT/'koi97_parity.json').write_text(json.dumps(parity(),indent=2))
    numerical().to_csv(OUT/'exposure_interpolation.csv',index=False)
    stability(table)
    figures()

if __name__=='__main__':main()
