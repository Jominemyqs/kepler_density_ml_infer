"""Full-window comparison, holdout predictions, and post-fit external validation."""
import json,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from koi196_fit import Kepler41
from koi196_orbit import OUT,P,phase_shift
from koi1_checks import depth_check,fine_check
from koi1_predict import run as predictive
from koi98_scale import normalized,quantiles
from koi98_window_mcmc import NAMES
from stellar_scoring import external,crps,LEVELS
from scipy.stats import norm
from archive import ROOT

SCENARIOS={'O0':'Circular','O1':'Coughlin CLM','O2pub':'Published timing','O3':'SOPHIE velocities','O4pub':'Timing + SOPHIE','O5':'Weak components'}
RAW=('O2','O4')
def checks(label):
    for side in ('train','all'):
        info=json.loads((OUT/f'mh_{label}_{side}.json').read_text())
        if not info['passed']:raise ValueError(f'{label} {side} failed chain diagnostics')
    predictive(label,Kepler41,OUT)
    pd.DataFrame(depth_check(label,Kepler41,OUT)).to_csv(OUT/f'depth_{label}.csv',index=False)
    if label in ('O1','O4pub'):
        pd.DataFrame([fine_check(label,Kepler41,OUT)]).to_csv(OUT/f'fine_{label}.csv',index=False)

def results():
    fit=[];marginals=[];sens=[];chains=[];cross=[]
    g=pd.read_csv(ROOT/'results/stellar_validation/gaia_screen.csv').set_index('koi').loc['K00196.01']
    sigma=1408*(g.iso_rho_err1-g.iso_rho_err2)/2
    for lab in [*SCENARIOS,*RAW]:
        p=np.load(OUT/f'mh_{lab}_all.npz')['physical'];a=p.reshape(-1,len(NAMES))
        h,k=a[:,5],a[:,6];e=np.hypot(h,k)
        diag=json.loads((OUT/f'mh_{lab}_all.json').read_text())
        train=json.loads((OUT/f'mh_{lab}_train.json').read_text())
        qs=np.quantile(a,LEVELS,axis=0).T
        for col,vals in zip(NAMES+['e'],[*qs,np.quantile(e,LEVELS)]):
            marginals.append(dict(scenario=lab,parameter=col,**dict(zip(['p025','p16','median','p84','p975'],vals))))
        for i,c in enumerate(p):
            chains.append(dict(scenario=lab,chain=i+1,rho=np.median(c[:,0]),k=np.median(c[:,6]),h_min=c[:,5].min(),
                               h_max=c[:,5].max(),alias_fraction=(c[:,5]>.25).mean(),grazing=(c[:,1]+c[:,2]>1).mean()))
        row=dict(scenario=lab,primary=lab in SCENARIOS,**dict(zip(['p025','p16','median','p84','p975'],qs[0])),
                 frac68_pct=50*(qs[0,3]-qs[0,1])/qs[0,2],rho_k_corr=np.corrcoef(a[:,0],k)[0,1] if e.any() else np.nan,
                 rho_b_corr=np.corrcoef(a[:,0],a[:,1])[0,1],p_sec_grazing=((a[:,1]*(1+k)/(1-k)>1-a[:,2])&(a[:,1]*(1+k)/(1-k)<1+a[:,2])).mean(),p_no_occultation=(a[:,1]*(1+k)/(1-k)>=1+a[:,2]).mean(),p_k_negative=(k<0).mean(),p_k_le_clm=(k<=-.217).mean(),
                 max_rhat=max(diag['max_rhat'],train['max_rhat']),min_ess=min(diag['min_ess'],train['min_ess']),
                 sec_both=diag['seconds']+train['seconds'])
        ppc=pd.read_csv(OUT/f'ppc_{lab}.csv').set_index('side').loc['holdout']
        row.update(holdout_log_score=ppc.log_predictive,holdout_mcse=ppc.batch_mcse,holdout_rms=ppc.fold_rms,
                   holdout_lag1=ppc.lag1,rep_lag_hi=ppc.lag1_hi)
        if lab in SCENARIOS:
            y=g.rho_dr3_kg_m3
            row.update(external(p[:,:,0],y,sigma,np.random.default_rng(41196)))
            upper=1408*g.iso_rho_err1;lower=-1408*g.iso_rho_err2
            sig=np.where(a[:,0]>=y,upper,lower)
            row['asymmetric_log_score']=logsumexp(norm.logpdf(y,a[:,0],sig))-np.log(len(a))
            rng=np.random.default_rng(41196)
            eps=rng.normal(size=64000)
            obs=rng.choice(a[:,0],size=len(eps))-eps*np.where(eps>=0,upper,lower)
            row['asymmetric_crps']=crps(obs,y)
        fit.append(row)
        if lab in ('O3','O4pub','O5','O2pub'):
            for scale in (.05,.15,.20):
                lw=-.5*e**2*(scale**-2-.1**-2);w=normalized(lw)
                q=quantiles(a[:,0],w);cm=[quantiles(c[:,0],normalized(v))[2] for c,v in zip(p,lw.reshape(p.shape[:2]))]
                sens.append(dict(scenario=lab,sigma_hk=scale,ess_fraction=1/(len(w)*(w@w)),
                                 max_weight=w.max(),chain_median_range=np.ptp(cm),**dict(zip(['p025','p16','median','p84','p975'],q))))
        if lab=='O4pub':
            from model import scaled_axis
            # batman defines t0 at edge-on conjunction. Minimize projected separation
            # around secondary conjunction with Newton steps in true longitude.
            ci=a[:,1]*(1+k)/(scaled_axis(np.log10(a[:,0]),P)*(1-e**2))
            u=np.full(len(e),1.5*np.pi);om=np.arctan2(k,h)
            def deriv(t):
                d=np.cos(t)**2+ci**2*np.sin(t)**2
                return 2*(ci**2-1)*np.cos(t)*np.sin(t)/d+2*e*np.sin(t-om)/(1+e*np.cos(t-om))
            for _ in range(6):u-=deriv(u)/((deriv(u+1e-5)-deriv(u-1e-5))/2e-5)
            from koi1_orbit import mean_anomaly
            delta=(mean_anomaly(u-om,e)-mean_anomaly(1.5*np.pi-om,e))/(2*np.pi)
            u0=phase_shift(h,k)+a[:,7]/(86400*P)+.001
            def logtiming(t):return -.5*(t/np.where(t>=0,.004,.011))**2
            w=normalized(logtiming(u0+delta)-logtiming(u0))
            (OUT/'clock_check.json').write_text(json.dumps(dict(p95_abs_shift_sec=np.quantile(abs(delta)*86400*P,.95),
                median_shift=quantiles(a[:,0],w)[2]-np.median(a[:,0]),ess_fraction=1/(len(w)*(w@w))),indent=2))
    tab=pd.DataFrame(fit);tab['holdout_delta_circular']=tab.holdout_log_score-tab.iloc[0].holdout_log_score
    for name,rows in [('comparison',tab),('marginals',marginals),('sensitivity',sens),('chain_modes',chains)]:
        pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False)
    plot(tab)
    for _,r in pd.read_csv(ROOT/'results/stellar_followup/seismic_scores.csv').query("layer=='case_reference'").iterrows():
        cross.append([r.koi,'seismic',r.model,r.lo68,r['median'],r.hi68,r.reference,r.sigma,r.log_score,r.crps,r.validation_scope])
    d=ROOT/'results/stellar_validation'
    a=pd.read_csv(d/'posterior_models.csv').query("mode=='event_eclipse' and koi in (22,127)").set_index('koi')
    b=pd.read_csv(d/'external_scores.csv').query("mode=='event_eclipse' and source=='DR3'").set_index('koi')
    for i,v in a.iterrows():
        r=b.loc[i];cross.append([i,'DR3','folded eclipse',v.q16,v['median'],v.q84,r.reference,r.sigma,r.log_score,r.crps,'folded conditional, empirical covariance'])
    for _,r in pd.read_csv(ROOT/'results/stellar_followup/gaia_scores.csv').query("mode=='event_eclipse' and koi!=196").iterrows():
        cross.append([r.koi,'DR3','folded eclipse',r.lo68,r['median'],r.hi68,r.reference,r.sigma,r.log_score,r.crps,'catalog joint eccentricity, held-out covariance discrepancy'])
    r=tab.set_index('scenario').loc['O4pub'];cross.append([196,'DR3','full window, published clock + RV',r.p16,r['median'],r.p84,r.reference,r.sigma,r.log_score,r.crps,'RV asymmetry and phase model conditional'])
    pd.DataFrame(cross,columns=['koi','reference_type','model','p16','median','p84','external','external_sd','log_score','crps','scope']).to_csv(OUT/'cross_system.csv',index=False)

def plot(tab):
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.2),layout='constrained')
    ax,bx=axes
    for i,(key,label) in enumerate(SCENARIOS.items()):
        r=tab.set_index('scenario').loc[key]
        ax.plot([r.p025,r.p975],[i,i],color='C0',lw=1)
        ax.plot([r.p16,r.p84],[i,i],color='C0',lw=4);ax.scatter(r['median'],i,color='C0',s=18)
    ax.axvspan(r.reference-r.sigma,r.reference+r.sigma,color='C1',alpha=.18,label='Gaia ±1σ')
    ax.set(yticks=range(len(SCENARIOS)),yticklabels=list(SCENARIOS.values()),xlabel='Stellar density (kg/m³)')
    ax.invert_yaxis();ax.legend()
    for lab in ['O1','O4pub','O5']:
        p=np.load(OUT/f'mh_{lab}_all.npz')['physical'].reshape(-1,10)[::25]
        bx.scatter(p[:,6],p[:,0],s=4,alpha=.25,label=SCENARIOS[lab])
    bx.set(xlabel='e sin ω',ylabel='Stellar density (kg/m³)');bx.legend()
    fig.savefig(OUT/'orbital_density.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(8,6),layout='constrained')
    t=np.load(OUT/'timing.npz')
    for key,label in [('q1_2','Q1'),('q2_2','Q2'),('both_2','Q1+Q2')]:
        axes[0].plot(t['phase']+.5,t[key],label=label)
    axes[0].axvline(.5,ls=':',color='.4');axes[0].set(xlabel='Occultation center (orbital phase)',ylabel='log L relative to zero depth')
    axes[0].legend()
    d=np.load(OUT/'ppc_O4pub_holdout.npz');hour=(d['edges'][1:]+d['edges'][:-1])*12
    obs=np.median(d['folds'][:,0],axis=0);lo,hi=np.quantile(d['folds'][:,1],[.025,.975],axis=0)
    axes[1].fill_between(hour,lo,hi,alpha=.23,label='Pointwise 95% replicate');axes[1].plot(hour,obs,color='.15',label='Q6–7 residual')
    axes[1].set(xlabel='Hours from predicted primary transit',ylabel='Relative flux (ppm)');axes[1].legend()
    fig.savefig(OUT/'clock_and_holdout.png',dpi=170);plt.close(fig)

if __name__=='__main__':
    if len(sys.argv)>1:
        for label in sys.argv[1:]:checks(label)
    else:results()

