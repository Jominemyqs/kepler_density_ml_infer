"""Orbit, geometry and density degeneracies within each conditional fit."""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from population_data import OUT

def audit():
    models=pd.read_csv(OUT/'model_diagnostics.csv')
    rows=[]
    qualified=models[(models['mode']=='source') & models.screen_pass].sort_values('host')
    fig,axes=plt.subplots(1,max(len(qualified),1),figsize=(3*max(len(qualified),1),3),layout='constrained',squeeze=False)
    axes_by_host=dict(zip(qualified.host,axes[0]))
    for m in models.itertuples():
        c=json.loads((OUT/'config'/f'{m.kic}.json').read_text())
        with np.load(OUT/m.samples) as f:
            p=f['physical']
        for i,planet in enumerate(c['planets']):
            j=4+i*5
            rho=p[:,:,0].ravel();b,r,h,k=[p[:,:,j+t].ravel() for t in range(4)]
            def corr(x,y):return np.corrcoef(x,y)[0,1] if np.std(y)>0 and np.std(x)>0 else np.nan
            rows.append(dict(kic=m.kic,koi=planet['koi'],mode=m.mode,chain_pass=m.chain_pass,
                screen_pass=m.screen_pass,corr_density_k=corr(rho,k),corr_density_b=corr(rho,b),
                corr_density_radius_ratio=corr(rho,r),corr_density_q1=corr(rho,p[:,:,1].ravel()),
                grazing_prob=np.mean(b+r>1),k16=np.quantile(k,.16),k50=np.median(k),k84=np.quantile(k,.84)))
            if m.mode=='source' and m.screen_pass and i==0:
                ax=axes_by_host[m.host];ids=np.random.default_rng(m.kic).choice(len(rho),3000,replace=False)
                ax.hexbin(k[ids],rho[ids],gridsize=34,mincnt=1,cmap='Blues')
                ax.set_title(f'KOI-{m.host}');ax.set_xlabel('e sin ω')
    axes[0,0].set_ylabel('Stellar density (kg/m³)')
    fig.savefig(OUT/'density_eccentricity.png',dpi=160);plt.close(fig)
    pd.DataFrame(rows).to_csv(OUT/'geometry.csv',index=False)
if __name__=='__main__':audit()
