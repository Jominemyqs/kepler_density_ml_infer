"""Freeze physical comparison rows before scoring either external catalogue release."""
from unittest.mock import patch
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from koi850_fit import OUT,SOURCE,SCENARIOS
from koi850_evidence import OUT as META
from koi850_rv import tsv
from hier_external import scores
from hier_events import quantile
import hier_tables

def files(label):
    where=SOURCE if label=='source' else OUT
    key='850' if label=='source' else label
    return where,key

def corr(x,y,w):
    x=x-w@x;y=y-w@y
    return (w*x)@y/np.sqrt(((w*x)@x)*((w*y)@y))

def physical():
    tables=[]
    for name in (*SCENARIOS,'rv'):
        where,key=files(name)
        with patch.object(hier_tables,'OUT',where):table=hier_tables.summarize(key)
        p=np.load(where/f'bridge_{key}.npz')['physical']
        with np.load(where/f'weights_{key}.npz') as weights:
            for i,r in table.iterrows():
                w=weights[r.model].sum(1);w/=w.sum()
                for col,vals in [('k',p[:,7]),('h',p[:,6]),('e',np.hypot(p[:,6],p[:,7])),('b',p[:,4]),('r',p[:,5]),('q1',p[:,1]),('q2',p[:,2])]:
                    for pct,val in zip([2.5,16,50,84,97.5],quantile(vals,w)):
                        table.loc[i,f'{col}_{pct}']=val
                if name!='circular':table.loc[i,'corr_rho_k']=corr(p[:,0],p[:,7],w)
                table.loc[i,'rho_mcse_4group']=np.std([quantile(a,v/v.sum())[2] for a,v in zip(np.split(p[:,0],4),np.split(w,4))],ddof=1)/2
                table.loc[i,'host_fraction']=p[0,3]
        table['scenario']=name;tables.append(table)
    d=pd.concat(tables,ignore_index=True)
    d.to_csv(OUT/'physical.csv',index=False)
    return d

def external(d):
    g=pd.read_csv(SOURCE.parent/'stellar_validation/gaia_screen.csv').query('kic==6291653').iloc[0]
    b=tsv(META/'berger_table3.tsv').iloc[0]
    refs={'GKTH_v1':(g.rho_dr3_kg_m3,1408*(g.iso_rho_err1-g.iso_rho_err2)/2),
          'GKTH_published':(1408*b['rho*'],1408*(b['E_rho*']+b['e_rho*'])/2)}
    rows=[]
    for r in d.itertuples():
        if not r.valid:continue
        where,key=files(r.scenario)
        p=np.load(where/f'bridge_{key}.npz')['physical'][:,0]
        w=np.load(where/f'weights_{key}.npz')[r.model].sum(1)
        for label,(y,s) in refs.items():
            lp,crps,pit=scores(p,w,y,s)
            group=np.array([scores(pp,ww,y,s) for pp,ww in zip(np.split(p,4),np.split(w,4))])
            se=group.std(axis=0,ddof=1)/2
            rows.append(dict(scenario=r.scenario,model=r.model,release=label,gaia_rho=y,gaia_sigma=s,
                median_difference=r.rho50-y,log_density=lp,crps=crps,percentile=100*pit,
                log_density_mcse=se[0],crps_mcse=se[1],percentile_mcse=100*se[2]))
    ext=pd.DataFrame(rows);ext.to_csv(OUT/'external.csv',index=False)
    return ext

def figure(d,ext):
    labels={'source':'Shabram summary','circular':'Circular','weak':'Weak orbit','rv':'Weak orbit + RV','blend95':'95% target light','limb':'Atmosphere LD'}
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.3),layout='constrained')
    y=ext.iloc[0];axes[0].axvspan(y.gaia_rho-y.gaia_sigma,y.gaia_rho+y.gaia_sigma,color='#f1d2a1',label='GKTH v1, 1σ')
    for j,(name,title) in enumerate(labels.items()):
        row=d[(d.model=='M1')&(d.scenario==name)].iloc[0]
        axes[0].plot([row.rho025,row.rho975],[j,j],color='#32628a',lw=1)
        axes[0].plot([row.rho16,row.rho84],[j,j],color='#32628a',lw=4,solid_capstyle='round')
        axes[0].scatter(row.rho50,j,color='#183a54',s=22,zorder=4)
    axes[0].set_yticks(range(len(labels)),labels.values());axes[0].invert_yaxis()
    axes[0].set_xlabel('M1 stellar density (kg m$^{-3}$), 68% and 95%');axes[0].legend(frameon=False)
    z=np.load(OUT/'bridge_rv.npz')['physical'];w=np.load(OUT/'weights_rv.npz')['M1'].sum(1)
    im=axes[1].scatter(z[:,7],z[:,0],s=6+1200*w,alpha=.5,c=z[:,4],cmap='viridis')
    axes[1].axhspan(y.gaia_rho-y.gaia_sigma,y.gaia_rho+y.gaia_sigma,color='#f1d2a1',zorder=-1)
    axes[1].set(xlabel='$e\\sin\\omega$',ylabel='Transit + APOGEE density (kg m$^{-3}$)');fig.colorbar(im,ax=axes[1],label='Impact parameter')
    fig.savefig(OUT/'density_orbit.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(10,3.7),layout='constrained')
    v=pd.read_csv(OUT/'rv_visits.csv').query('use')
    ax[0].errorbar(v.phase,v.VHelio,yerr=v.e_RV,fmt='o',color='#32628a',capsize=2)
    ax[0].set(xlabel='Orbital phase from primary ephemeris',ylabel='APOGEE RV (km/s)',title=f'{len(v)} retained visits')
    s=pd.read_csv(OUT/'secondary.csv')
    for label,title,color in [('search','Q13–15','#32628a'),('repeat','Q16–17','#ab542e')]:
        a=s[s.block==label];ax[1].plot(a.phase,a.depth_ppm,label=title,color=color)
        ax[1].fill_between(a.phase,a.depth_ppm-a.se_ppm,a.depth_ppm+a.se_ppm,color=color,alpha=.12)
    ax[1].axhline(0,color='.5',lw=.6);ax[1].set(xlabel='Trial eclipse phase',ylabel='Signed eclipse depth (ppm)')
    ax[1].legend(frameon=False);fig.savefig(OUT/'orbital_evidence.png',dpi=170);plt.close(fig)

if __name__=='__main__':
    table=physical()
    figure(table,external(table))
