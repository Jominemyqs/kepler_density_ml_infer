"""Evaluate archived physical posteriors against the same independent seismic error model."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from stellar_observations import ROOT,OUT as OLD
from stellar_scoring import external,LEVELS
OUT=ROOT/'results/stellar_followup'
RESULTS=ROOT/'results'

def run():
    hub=pd.read_csv(ROOT/'data/catalog/current_data_audit.csv').set_index('koi')
    rows=[]
    def record(i,model,layer,path,col,rhat,ess,check,stage,key='physical'):
        name=f'K{i:05d}.01';h=hub.loc[name]
        with np.load(path) as f:
            rho=f[key][:,:,col]
        q=np.quantile(rho,LEVELS)
        ext=external(rho,1000*h.huber_rho,1000*h.huber_e_rho,np.random.default_rng(65300+i))
        rows.append(dict(koi=i,kic=int(h.kic),layer=layer,model=model,lo95=q[0],lo68=q[1],median=q[2],hi68=q[3],
                    hi95=q[4],frac68_pct=50*(q[3]-q[1])/q[2],nlpd=-ext['log_score'],**ext,
                    rhat=rhat,min_ess=ess,check=check,validation_scope=stage,chain=str(path.relative_to(ROOT))))
    mtab=pd.read_csv(OLD/'posterior_models.csv')
    for i,mode in [(1,'blend_eclipse'),(5,'imaging_eclipse'),(97,'imaging_eclipse'),(98,'blend_eclipse')]:
        diag=json.loads((OLD/f'run_{i}_{mode}.json').read_text())[-1]
        assert diag['passed']
        p=OLD/f"{i}_{mode}_{diag['draws']}.npz"
        v=mtab[(mtab.koi==i)&(mtab['mode']==mode)].iloc[0]
        check=f'folded held-out Q tail {v.test_p_Q:.3g}'
        record(i,mode,'common_fold',p,0,diag['max_rhat'],diag['min_ess'],check,'common folded diagnostic')
        if i==5:record(i,mode,'case_reference',p,0,diag['max_rhat'],diag['min_ess'],check,'preliminary; triple host, shallow transit')
    for i,folder,stem,typ,stage,check in [
        (1,'koi1_orbit','mh_O4_all','case_reference','orbital attribution supported','late-block OU depth tail 0.006'),
        (98,'koi98_noise_scale','direct_ou','case_reference','dilution effect robust under tested noise','late quarter phase residual remains'),
        (98,'koi98_noise_scale','direct_ou_image','imaging_sensitivity','alternate primary-host imaging conversion','external-input sensitivity')]:
        loc=RESULTS/folder;info=json.loads((loc/(stem+'.json')).read_text());assert info['passed']
        record(i,stem,typ,loc/(stem+'.npz'),0,info['max_rhat'],info['min_ess'],check,stage)
    loc=RESULTS/'koi97_model_diagnostics'
    info=json.loads((loc/'event_noise.json').read_text())
    with np.load(loc/'event_noise_chain.npz') as archive:
        col=list(archive['columns']).index('rho_kg_m3')
    record(97,'event_noise','case_reference',loc/'event_noise_chain.npz',col,max(info['rhat']),min(info['ess']),
           'folded max and event-depth spread pass; OOT covariance remains','matched algorithm and conditional mean-shape reference','chain')
    d=pd.DataFrame(rows).sort_values(['koi','layer']);d.to_csv(OUT/'seismic_scores.csv',index=False)
    fig,axes=plt.subplots(2,2,figsize=(8.4,4.9),layout='constrained')
    for (i,group),ax in zip(d.groupby('koi'),axes.flat):
        ax.axvspan(group.reference.iloc[0]-group.sigma.iloc[0],group.reference.iloc[0]+group.sigma.iloc[0],color='C1',alpha=.22)
        for j,r in enumerate(group.itertuples()):
            ax.plot([r.lo95,r.hi95],[j,j],c='C0');ax.plot([r.lo68,r.hi68],[j,j],c='C0',lw=4)
            ax.scatter(r.median,j,c='k',s=13)
        ax.set(yticks=range(len(group)),yticklabels=group.layer.str.replace('_',' '),title=f'KOI-{i}.01',xlabel='Density (kg/m³)')
        ax.margins(y=.5)
    fig.suptitle('Transit posteriors (68%, 95%) and independent seismic ±1 SD')
    fig.savefig(OUT/'four_seismic.png',dpi=170);plt.close(fig)
if __name__=='__main__':run()

