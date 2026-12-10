"""Score frozen time blocks, numerical accuracy and external measurements at host level."""
import json
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import chi2
from population_data import ROOT, OUT, OLD
from population_model import HostModel
from stellar_scoring import external, weighted_quantiles

def model_rows(kic,mode,design):
    tag=f'{kic}_{mode}'
    base=OUT/'chains'/tag
    ref=OUT/'refined'/tag
    path=ref if ref.with_suffix('.json').exists() else base
    d=json.loads(path.with_suffix('.json').read_text())
    parent=json.loads(base.with_suffix('.json').read_text())
    with np.load(path.with_suffix('.npz')) as data:
        x=data['x'];p=data['physical']
    rho=p[:,:,0]
    fit=HostModel(kic,mode); test=HostModel(kic,mode,'test'); fine=HostModel(kic,mode,fine=True)
    # Equal draws from each independent chain for all predictive integrals.
    ix=np.linspace(0,x.shape[1]-1,min(256,x.shape[1]),dtype=int)
    sub=x[:,ix].reshape(-1,x.shape[-1]);rsub=rho[:,ix].ravel()
    lw=np.array([fine.logp(t)-fit.logp(t) for t in sub])
    w=np.exp(lw-logsumexp(lw));wd=weighted_quantiles(rsub,w)
    quant=np.quantile(rho,[.025,.16,.50,.84,.975])
    lo,mid,hi=np.quantile(rsub,[.16,.5,.84])
    numerical_ess=1/(len(w)*sum(w*w));shift=(wd[2]-mid)/((hi-lo)/2)
    resolved=bool(numerical_ess>=.5 and abs(shift)<=.25)
    rows=[]; profiles=[]
    for side,model in [('fit',fit),('test',test)]:
        whitened=np.array([model.residual(t)[0] for t in sub])
        lognorm=0.;off=0
        def metrics(res,normalizer):
            n=res.shape[-1]
            Q=(res*res).sum(1)
            lp=-.5*(Q+n*np.log(2*np.pi))+normalizer
            by_chain=logsumexp(lp.reshape(len(x),-1),axis=1)-np.log(len(lp)//len(x))
            return dict(bins=n,log_predictive=logsumexp(lp)-np.log(len(lp)),
                        log_score_chain_se=np.std(by_chain,ddof=1)/np.sqrt(len(x)),q50=np.median(Q),
                        p_upper=np.mean(chi2.sf(Q,n)))
        for planet,(_,_,y,inv) in zip(model.planets,model.parts):
            end=off+len(y);R=whitened[:,off:end];raw=R@np.linalg.inv(inv).T
            norm=np.log(np.diag(inv)).sum();lognorm+=norm
            rows.append(dict(side=side,koi=planet['koi'],**metrics(R,norm)))
            if side=='test':
                with np.load(OUT/'observations'/(planet['koi']+'.npz')) as arr:
                    phase=(arr['edges'][:-1]+arr['edges'][1:])[arr['test_bins']]*12
                    sd=np.sqrt(np.diag(arr['test_cov'])+raw.var(0))
                profiles.extend(dict(koi=planet['koi'],hours=t,resid_ppm=-mu*1e6,pred_sd_ppm=s*1e6,z=-mu/s)
                                for t,mu,s in zip(phase,raw.mean(0),sd))
            off=end
        rows.append(dict(side=side,koi='joint',**metrics(whitened,lognorm)))
    held=all(.025<=r['p_upper']<=.975 for r in rows if r['side']=='test')
    cal_ok=bool((design.cal_oot_sd.between(.8,1.2)&design.cal_oot_lag1.abs().le(.1)).all())
    passed=bool(d['passed'] and resolved and held and cal_ok)
    model=dict(kic=kic,host=fit.cfg['host'],mode=mode,samples=str(path.with_suffix('.npz').relative_to(OUT)),
        chain_pass=d['passed'],rhat=d['rhat'],ess=d['ess'],steps=d['steps'],seconds=d['seconds']+(parent['seconds'] if path==ref else 0),
        q025=quant[0],q16=quant[1],median=quant[2],q84=quant[3],q975=quant[4],halfwidth_pct=50*(quant[3]-quant[1])/quant[2],
        quadrature_ess=numerical_ess,quadrature_median_shift_hw=shift,quadrature_pass=resolved,cal_noise_pass=cal_ok,
        holdout_pass=held,screen_pass=passed,host_joint_test_logscore=rows[-1]['log_predictive'],
        host_joint_test_p=rows[-1]['p_upper'],host_joint_test_se=rows[-1]['log_score_chain_se'],
        physical_flux_fraction=np.median(p[:,:,3]),
        max_grazing_prob=max((p[:,:,4+j*5]+p[:,:,5+j*5]>1).mean() for j in range(fit.n)))
    for record in rows+profiles:record.update(kic=kic,host=fit.cfg['host'],mode=mode)
    return model,rows,profiles,rho

def run():
    audit=pd.read_csv(OUT/'target_audit.csv')
    split=pd.read_csv(OUT/'split.csv')
    gaia=pd.read_csv(OLD/'gaia_screen.csv').set_index('koi')
    star=pd.read_csv(ROOT/'data/catalog/current_data_audit.csv').set_index('koi')
    models=[];block=[];prof=[];refs=[]
    for job in json.loads((OUT/'jobs.json').read_text()):
        kic,mode=job['kic'],job['mode']
        m,rows,profiles,rho=model_rows(kic,mode,split[split.kic==kic])
        models.append(m);block.extend(rows);prof.extend(profiles)
        a=audit[audit.kic==kic].iloc[0];g=gaia.loc[a.koi];st=star.loc[a.koi]
        if not m['chain_pass']:continue
        pairs=[]
        if a.seismic:pairs.append(('seismic',1000*st.huber_rho,1000*st.huber_e_rho))
        if a.dr3_eligible and a.dr3_density_available:
            pairs.append(('Gaia_DR3',g.rho_dr3_kg_m3,1408*(g.iso_rho_err1-g.iso_rho_err2)/2))
        for source,y,s in pairs:
            assert np.isfinite(y+s) and s>0
            refs.append(dict(kic=kic,host=a.host,mode=mode,source=source,screen_pass=m['screen_pass'],
                **external(rho,y,s,np.random.default_rng(kic))))
    df=pd.DataFrame(models)
    comps=[]
    for host,group in df.groupby('host'):
        g=group.set_index('mode')
        for alternative in g.index.drop('source'):
            s,b=g.loc['source'],g.loc[alternative]
            diff=s['median']-b['median']; ratio=(s.q84-s.q16)/(b.q84-b.q16)
            hw=2*diff/(b.q84-b.q16)
            comps.append(dict(host=host,kic=s.kic,comparison='source_minus_'+alternative,delta_kg_m3=diff,
                delta_alternative_halfwidth=hw,width_ratio=ratio,sensitive=(abs(hw)>1 or max(ratio,1/ratio)>=2),
                both_chain_pass=s.chain_pass and b.chain_pass,both_screen_pass=s.screen_pass and b.screen_pass,
                screened_sensitive=(abs(hw)>1 or max(ratio,1/ratio)>=2) if s.screen_pass and b.screen_pass else np.nan,
                delta_logscore_mcse=np.hypot(s.host_joint_test_se,b.host_joint_test_se),
                delta_joint_holdout_logscore=s.host_joint_test_logscore-b.host_joint_test_logscore))
    for filename,data in [('model_diagnostics',df),('block_scores',block),('holdout_residuals',prof),
                          ('external_scores',refs),('sensitivity',comps)]:
        pd.DataFrame(data).to_csv(OUT/(filename+'.csv'),index=False)
    # This separate product never emits densities for a failed numerical or predictive check.
    outcome=df[df['mode']=='source'].copy()
    for c in ['q025','q16','median','q84','q975','halfwidth_pct']:
        outcome.loc[~outcome.screen_pass,c]=np.nan
    origin=audit.groupby('host')['prior_class'].first()
    outcome['orbit_evidence']=outcome.host.map(origin)
    outcome.loc[outcome.host.isin([1,196]),'orbit_evidence']='audited RV and eclipse clock given ephemeris'
    outcome['interpretation']=np.where(outcome.screen_pass,'conditional fit-block result','withhold density')
    outcome.to_csv(OUT/'host_outcomes.csv',index=False)
    # Merge published case-study results only after pilot decisions have been computed.
    previous=pd.read_csv(ROOT/'results/stellar_followup/seismic_scores.csv')
    subset=previous[previous.layer.isin(['case_reference','imaging_sensitivity'])].copy()
    subset=subset.merge(outcome[['kic','screen_pass']],on='kic',how='left')
    subset.to_csv(OUT/'archived_seismic_comparison.csv',index=False)
    plot(df,pd.DataFrame(prof))

def plot(df,p):
    import matplotlib.pyplot as plt
    f,ax=plt.subplots(figsize=(9,6),layout='constrained')
    hosts=sorted(df.host.unique())
    for mode,shift,color in [('circular',-.13,'C0'),('source',.13,'C1')]:
        g=df[df['mode']==mode]
        for _,r in g.iterrows():
            if not r.chain_pass:continue
            y=hosts.index(r.host)+shift
            ax.plot([r.q16,r.q84],[y,y],color=color,lw=2)
            ax.plot(r['median'],y,'o',mfc=color if r.screen_pass else 'white',mec=color)
        ax.plot([],[],color=color,label=mode)
    ax.set(yticks=range(len(hosts)),yticklabels=hosts,xscale='log',xlabel='Physical density (kg/m³), median and 68%',ylabel='KOI host')
    ax.legend();ax.set_title('Chain-qualified comparisons · filled marker passes all screens')
    f.savefig(OUT/'pilot_density.png',dpi=165);plt.close(f)
    f,axes=plt.subplots(4,3,figsize=(10,8),layout='constrained')
    for host,ax in zip(hosts,axes.ravel()):
        g=p[(p.host==host)&(p['mode']=='source')]
        for tag,z in g.groupby('koi'):ax.plot(z.hours,z.z,'.-',lw=1,ms=3,label=tag[-2:])
        ax.axhspan(-2,2,color='0.85',zorder=-1);ax.axhline(0,color='.6',lw=.5);ax.set_title(f'KOI-{host}')
        if g.koi.nunique()>1:ax.legend(fontsize=7)
    f.supxlabel('Hours from catalog mid-transit');f.supylabel('Held-out flux minus prediction / predictive SD')
    f.savefig(OUT/'pilot_holdout.png',dpi=160);plt.close(f)

if __name__=='__main__':run()
