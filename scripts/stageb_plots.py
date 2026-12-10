import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import pandas as pd
import numpy as np
from stageb_sampler import OUT

def run():
    A=pd.read_csv(OUT/'compression.csv');E=pd.read_csv(OUT/'empirical_compression.csv')
    depth=pd.read_csv(OUT/'depth_profiles.csv')
    fig,ax=plt.subplots(2,2,figsize=(10,6),layout='constrained')
    for i,host in enumerate((97,98)):
        rows=[]
        for family,df in [('Empirical',E),('Event effects',A)]:
            for r in df[df.host==host].itertuples():
                if r.rep=='fold' and family=='Event effects' and 'ensemble' in set(df.rep):continue
                rows.append((family+' / '+('fold' if r.rep=='ensemble' else r.rep),r))
        for j,(label,r) in enumerate(rows):
            color='C0' if r.passed else '.6'
            ax[i,0].plot([r.rho16,r.rho84],[j,j],color=color,lw=2)
            ax[i,0].plot(r.rho50,j,'o',mec=color,mfc=color if r.passed else 'white')
        ax[i,0].set(yticks=range(len(rows)),yticklabels=[r[0] for r in rows],xlabel='Density (kg/m³)',title=f'KOI-{host} · median and 68%')
        for rep in ['fold','full']:
            d=depth[(depth.host==host)&(depth.rep==rep)];b=d.groupby('ln_sd').relative_loglike
            a,m,c=[b.quantile(q) for q in [.16,.5,.84]]
            ax[i,1].plot(100*np.exp(m.index),m,label=rep)
            ax[i,1].fill_between(100*np.exp(m.index),a,c,alpha=.15)
        ax[i,1].set(xscale='log',ylim=(-12,.5),xlabel='Event-depth SD (% of depth)',ylabel='Relative log likelihood')
        ax[i,1].legend()
    fig.savefig(OUT/'compression.png',dpi=155);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(9,3.8),layout='constrained')
    for k,host,ax in zip([11086270,12252424],[124,153],axs):
        for i in (0,1):
            with np.load(OUT/'chains'/f'duration_{k}_{i}.npz') as d:
                p=d['physical'][:,::30].reshape(-1,14)
            ax.scatter(p[:,4],p[:,9],s=2,alpha=.16,label=f'seed {i+1}')
        ax.set(title=f'KOI-{host}',xlabel='Impact parameter, planet 1',ylabel='Impact parameter, planet 2');ax.legend(markerscale=3)
    fig.savefig(OUT/'shared_geometry.png',dpi=155);plt.close(fig)
    h=pd.read_csv(OUT/'blind_hosts.csv').sort_values('host')
    labels=['chain_pass','numeric_pass','noise_pass','pp_pass','released']
    values=h.reindex(columns=labels).apply(lambda v:v.map({True:1.,False:0.})).to_numpy(float)
    values[h.status.ne('evaluated'),:]=np.nan
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
    cm=ListedColormap(['#b35c41','#3c8978']);cm.set_bad('#d5d6d7')
    ax.imshow(np.ma.masked_invalid(values),cmap=cm,vmin=0,vmax=1,aspect='auto')
    ax.set(xticks=range(5),xticklabels=['Sampling','Integration','Noise','Held-out fit','All gates'],
           yticks=range(len(h)),yticklabels=[f'KOI-{i}' for i in h.host],title='Host-disjoint validation')
    for (i,j),v in np.ndenumerate(values):
        ax.text(j,i,'—' if np.isnan(v) else ('Pass' if v else 'Flag'),ha='center',va='center',color='black')
    fig.savefig(OUT/'blind_checks.png',dpi=155);plt.close(fig)
if __name__=='__main__':run()
