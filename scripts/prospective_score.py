"""Evaluate the frozen protocol; keep computationally qualified and scientific outputs separate."""
import json
import sys
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from stageb_assess import full_check,integration,pred_score,take
from stageb_windows import EventTarget
from prospective_predict import Prediction
from prospective_fit import OUT,OLD,PILOT,paths
from stellar_scoring import external

def weights(logs):
    w=np.exp(logs-logsumexp(logs))
    return w,1/(w@w)

def quantile(x,w=None):
    levels=[.025,.16,.5,.84,.975]
    if w is None:return np.quantile(x,levels)
    i=np.argsort(x)
    return np.interp(levels,np.cumsum(w[i])-.5*w[i],x[i])

def accepted_tail(values):
    return all(np.isfinite(v) and .025<=v<=.975 for v in values)

def one(k,mode,tag,design):
    prefix=OUT/'chains'/tag
    info=json.loads(prefix.with_suffix('.json').read_text())
    # 4 x 64 draws retain independent group membership.
    x,p,allp=take(prefix.with_suffix('.npz'),64)
    fit=EventTarget(k,'full',mode=mode)
    fine=EventTarget(k,'full',mode=mode,fine=True)
    test=EventTarget(k,'full',side='test',mode=mode)
    lw=np.array([fine.logp(v)-fit.logp(v) for v in x])
    ef,shift=integration(lw,p[:,0])
    computational=bool(info['passed'] and ef>=.5 and abs(shift)<=.25)
    pred=Prediction(test)
    test_sets={task:[] for task in ('unconditional','conditional')}
    flats=[];full=[]
    for v in x:
        d,flat=pred.inner_scores(v)
        for task,z in d.items():test_sets[task].append(z)
        flats.append(flat)
        with np.errstate(divide='ignore',invalid='ignore'):
            full.append(full_check(test,v)[:2])
    full=np.array(full)
    main=dict(kic=k,host=design.host,cadence=design.cadence,mode=mode,chain=tag,
        rhat=info['rhat'],ess=info['ess'],chain_ok=info['passed'],fine_ess=ef,
        fine_shift=shift,computational=computational,held_events=test.win.n,
        cal_oot_sd=design.oot_sd,cal_lag=design.lag,
        noise_ok=bool(.8<=design.oot_sd<=1.2 and abs(design.lag)<=.1),
        flat_fraction=np.mean(flats),whole_raw_tail=np.mean(full[:,1]),
        whole_logscore=pred_score(full[:,0])[0],whole_score_mcse=pred_score(full[:,0])[1])
    if computational:
        for fld,j in [('rho',0),('sd',9),('primary_flux',3)]:
            for suffix,val in zip(['025','16','50','84','975'],quantile(allp[:,:,j].ravel())):
                main[fld+suffix]=val
    events=[];sens=[]
    main['supported_events']=len(np.unique(test.win.event[pred.inner]))
    for task,records in test_sets.items():
        main[task+'_ok']=False
        if not records:continue
        for key in ['raw_tail','fold_tail','depth_tail','fold_sd_ppm','raw_points','bins']:
            main[task+'_'+key]=np.mean([r[key] for r in records])
        main[task+'_min_depth_rank']=min(r['observable_depths'] for r in records)
        joint,mcse=pred_score([r['inner_loglike'] for r in records])
        main[task+'_logscore']=joint
        main[task+'_score_mcse']=mcse
        vals=np.array([r['event_ll'] for r in records])
        elpd=logsumexp(vals,axis=0)-np.log(len(vals))
        epochs=test.win.data['epoch'][np.unique(test.win.event[pred.inner])]
        for ep,score in zip(epochs,elpd):
            events.append(dict(kic=k,host=design.host,mode=mode,task=task,epoch=int(ep),logscore=score))
        main[task+'_sum_event_score']=sum(elpd)
        main[task+'_ok']=accepted_tail([main[task+'_'+key] for key in ['raw_tail','fold_tail','depth_tail']])
    main['support_ok']=(main['supported_events']>=max(5,.5*test.win.n) and all(flats))
    main['qualified']=bool(computational and main['noise_ok'] and main['support_ok'] and main['conditional_ok'])
    if computational:
        sensitivity=Prediction(fit)
        logged=np.array([sensitivity.fit_sensitivity(v) for v in x])
        uniform=quantile(p[:,0])
        for i,label in enumerate(['formal_sigma_times_1.10','conditional_baseline_mean_only']):
            w,ess=weights(logged[:,i]);frac=ess/len(w)
            supported=(i==0 or logged[:,2].all())
            valid=supported and frac>=.5 and ess>=100
            row=dict(kic=k,host=design.host,mode=mode,scenario=label,draws=len(w),ess=ess,rel_ess=frac,valid=valid,
                flat_fraction=logged[:,2].mean(),max_weight=w.max(),chain_mass_min=w.reshape(4,-1).sum(1).min(),
                uniform_rho16=uniform[1],uniform_rho50=uniform[2],uniform_rho84=uniform[3])
            if valid:
                alt=quantile(p[:,0],w);width=uniform[3]-uniform[1]
                change=2*(alt[2]-uniform[2])/width
                ratio=(alt[3]-alt[1])/width
                row.update(zip(['rho025','rho16','rho50','rho84','rho975'],alt))
                row.update(shift_halfwidth=change,width_ratio=ratio,sensitive=abs(change)>.5 or not .8<=ratio<=1.25)
            sens.append(row)
    return main,events,sens

def run():
    mains=[];events=[];sensitivity=[]
    d=pd.read_csv(OUT/'design.csv')
    for row in d.itertuples():
        for mode in ('source','circular'):
            tag=f'{row.kic}_{mode}'
            if (OUT/'chains'/(tag+'_repeat.json')).exists():tag+='_repeat'
            if not (OUT/'chains'/(tag+'.json')).exists():
                mains.append(dict(host=row.host,kic=row.kic,mode=mode,status='not fitted',qualified=False));continue
            with paths():
                main,e,s=one(row.kic,mode,tag,row)
            main['status']='evaluated'
            mains.append(main); events.extend(e);sensitivity.extend(s)
    for name,rows in [('host_models',mains),('event_scores',events),('fit_sensitivity',sensitivity)]:
        pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False)
    # External reference eligibility is consulted only after internal outputs are written.
    from population_data import OLD as external_dir
    a=pd.read_csv(PILOT/'target_audit.csv').set_index('kic')
    g=pd.read_csv(external_dir/'gaia_screen.csv').set_index('kic')
    refs=[]
    for m in mains:
        k=m['kic'];eligible=bool(a.loc[k,'dr3_eligible'] and a.loc[k,'dr3_density_available'])
        rec=dict(kic=k,host=m['host'],mode=m['mode'],eligible=eligible,cautions=g.loc[k,'gaia_cautions'],qualified=m['qualified'])
        if eligible and m.get('computational',False):
            with np.load(OUT/'chains'/(m['chain']+'.npz')) as f:
                rec.update(external(f['physical'][:,:,0],g.loc[k,'rho_dr3_kg_m3'],
                    1408*(g.loc[k,'iso_rho_err1']-g.loc[k,'iso_rho_err2'])/2,np.random.default_rng(k)))
        refs.append(rec)
    pd.DataFrame(refs).to_csv(OUT/'external.csv',index=False)
if __name__=='__main__':run()

