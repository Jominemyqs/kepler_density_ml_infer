"""Fit diagnostics, untouched block scores, then externally screened host comparisons."""
import json
import numpy as np
import pandas as pd
from scipy.stats import chi2
from stageb_sampler import OUT,PILOT
from population_model import HostModel
from population_data import OLD
from stageb_windows import EventTarget
from stageb_assess import take,integration,pred_score,full_check
from stageb_blind import blind_paths
from stellar_scoring import external

def run():
    d=pd.read_csv(OUT/'blind_design.csv');labels=pd.read_csv(OUT/'selection.csv').set_index('kic')
    rows=[];refs=[];pairs=[];hostrows=[]
    for k,ds in d.groupby('kic'):
        host=int(ds.host.iloc[0]);route=ds.route.iloc[0];state={}
        if not ds.status.eq('ready').all():
            hostrows.append(dict(kic=k,host=host,route='withhold',status='; '.join(ds.status),released=False));continue
        modes=['source','circular']+(['unit'] if np.isfinite(labels.loc[k,'image']) else [])
        for mode in modes:
            prefix=f'C_{k}_{mode}_';rep='full' if route=='full' else 'fold';tag=prefix+rep
            path=OUT/'chains'/tag
            if not path.with_suffix('.json').exists():
                rows.append(dict(kic=k,host=host,route=route,mode=mode,release=False,status='sampler failed; see log'));continue
            info=json.loads(path.with_suffix('.json').read_text());x,p,allp=take(path.with_suffix('.npz'))
            with blind_paths():
                if rep=='full':
                    a=EventTarget(k,rep,mode=mode);f=EventTarget(k,rep,mode=mode,fine=True);t=EventTarget(k,rep,'test',mode)
                    F=np.array([full_check(t,v) for v in x]);full_ll,se=pred_score(F[:,0])
                    fold=np.array([t.values(v,'fold') for v in x])
                    tails=[F[:,1].mean(),F[:,2].mean(),chi2.sf(fold[:,1],fold[:,2]).mean()]
                    # The full-window transit likelihood is formally white after random effects.
                    # A failed calibration-autocorrelation check requires a further noise model.
                    full_tail,depth_tail,fold_tail=tails
                else:
                    a=HostModel(k,mode);f=HostModel(k,mode,fine=True);t=HostModel(k,mode,'test')
                    R=np.stack([t.residual(v)[0] for v in x]);off=0;tails=[]
                    for _,_,y,_ in t.parts:
                        n=len(y);tails.append(chi2.sf((R[:,off:off+n]**2).sum(1),n).mean());off+=n
                    Q=(R*R).sum(1);fold_tail=chi2.sf(Q,R.shape[1]).mean();tails.append(fold_tail)
                    lognorm=sum(np.log(np.diag(inv)).sum() for _,_,_,inv in t.parts)
                    full_ll,se=pred_score(-.5*(Q+R.shape[1]*np.log(2*np.pi))+lognorm)
                    depth_tail=full_tail=np.nan
                lw=np.array([f.logp(v)-a.logp(v) for v in x])
                ef,shift=integration(lw,p[:,0])
            phys=info['passed'];pp=all(.025<=tail<=.975 for tail in tails)
            numer=ef>=.5 and abs(shift)<=.25;noise=not ds.noise_flag.any()
            ok=bool(phys and pp and numer and noise)
            lo,l,med,h,hi=np.quantile(allp[:,:,0],[.025,.16,.5,.84,.975]);half=(h-l)/2
            m=dict(kic=k,host=host,route=route,mode=mode,status='evaluated',chain_pass=phys,
                rhat=info['rhat'],ess=info['ess'],numeric_pass=numer,numeric_ess=ef,numeric_shift_hw=shift,
                noise_pass=noise,pp_pass=pp,fold_tail=fold_tail,full_tail=full_tail,depth_tail=depth_tail,
                all_tails=json.dumps(tails),logscore=full_ll,score_mcse=se,release=ok,
                diagnostic_q025=lo,diagnostic_q16=l,diagnostic_median=med,diagnostic_q84=h,diagnostic_q975=hi)
            rows.append(m);state[mode]=m
            if phys:
                # These values are read only for post-fit scoring.
                g=pd.read_csv(OLD/'gaia_screen.csv');g=g[g.kic==k].iloc[0]
                audit=pd.read_csv(PILOT/'target_audit.csv');a=audit[audit.kic==k]
                if a.dr3_eligible.all() and a.dr3_density_available.all():
                    refs.append(dict(kic=k,host=host,mode=mode,release=ok,**external(allp[:,:,0],g.rho_dr3_kg_m3,
                        1408*(g.iso_rho_err1-g.iso_rho_err2)/2,np.random.default_rng(k))))
        s=state.get('source')
        for mode in ['circular','unit']:
            base=state.get(mode)
            if not (s and base):continue
            w1=s['diagnostic_q84']-s['diagnostic_q16'];w0=base['diagnostic_q84']-base['diagnostic_q16']
            delta=s['diagnostic_median']-base['diagnostic_median']
            pairs.append(dict(host=host,alternative=mode,delta=delta,width_ratio=w1/w0,delta_halfwidth=2*delta/w0,
                both_chains=s['chain_pass'] and base['chain_pass'],both_release=s['release'] and base['release'],
                sensitive=abs(2*delta/w0)>1 or max(w1/w0,w0/w1)>=2,delta_score=s['logscore']-base['logscore']))
        ok=bool(s and s['release'])
        out=dict(kic=k,host=host,route=route,status='evaluated' if s else 'sampler failure',released=ok,
            orbit_source=labels.loc[k,'source'],imaging=labels.loc[k,'image'],n_planets=labels.loc[k,'n'])
        if s:
            out.update({i:s[i] for i in ['rhat','ess','chain_pass','numeric_pass','noise_pass','pp_pass']})
            if ok:out.update({i:s['diagnostic_'+i] for i in ['q025','q16','median','q84','q975']})
        hostrows.append(out)
    for name,data in [('blind_models',rows),('blind_hosts',hostrows),('blind_external',refs),('blind_sensitivity',pairs)]:
        pd.DataFrame(data).to_csv(OUT/(name+'.csv'),index=False)
if __name__=='__main__':run()
