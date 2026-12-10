"""Orbital factors alone and after surface/periastron and inclination restrictions."""
import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.special import logsumexp
from model import scaled_axis
from koi1_orbit import RVGrid,eclipse
from koi1_inputs import OUT,ROW,P
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def run():
    rng=np.random.default_rng(84571);rv=RVGrid();rows=[];saves={};n=100000
    levels=[.025,.16,.5,.84,.975];fig,axes=plt.subplots(2,2,figsize=(9,6),layout='constrained')
    for j in range(6):
        tag=f'O{j}';scale={2:[.0016,.1],3:[.023,.046],4:[.0016,.046]}.get(j,[.1,.1])
        h,k=rng.normal(size=(2,n))*np.array(scale)[:,None];w=np.zeros(n)
        if j==0:h[:]=0;k[:]=0
        if j==1:
            for x,key in [(h,'ECOSW'),(k,'ESINW')]:
                z=x/.1;x[:]=ROW[key]+z*np.where(z>0,ROW[key+'_EUP'],ROW[key+'_ELO'])
        if j>=2:
            w=norm.logpdf(h,scale=.1)+norm.logpdf(k,scale=.1)-norm.logpdf(h,scale=scale[0])-norm.logpdf(k,scale=scale[1])
            if j in (2,4):w+=eclipse(h,k)
            if j in (3,4):
                val=rv.spline.ev(h,k);out=np.maximum(abs(h),abs(k))>rv.x[-1]
                val[out]=[rv(a,b) for a,b in zip(h[out],k[out])];w+=val
        e=np.hypot(h,k);rho=rng.uniform(0,6,n);r=rng.random(n);b=(1+r)*rng.random(n);a=scaled_axis(rho,P)
        valid=(e<1)&(a*(1-e)>1+r)&(b*(1+k)<a*(1-e**2))
        for physical,ok in [('external_only',e<1),('physical_support',valid)]:
            ww=np.where(ok,w,-np.inf);ww=np.exp(ww-logsumexp(ww))
            ids=rng.choice(n,14000,p=ww);v=np.array([h[ids],k[ids],e[ids],np.degrees(np.arctan2(k[ids],h[ids]))%360]).T
            if not j:v[:,3]=np.nan
            row=dict(scenario=tag,conditioning=physical,proposal_ess=1/(ww@ww),p_k_le_coughlin=ww[k<=-.087].sum())
            for col,name in enumerate(['h','k','e','omega_deg']):
                for pct,value in zip(['025','16','50','84','975'],np.quantile(v[:,col],levels)):row[name+pct]=value
            rows.append(row)
            if physical=='physical_support':saves[tag]=v
        for ax,col,name in zip(axes.flat,range(4),['h = e cos ω','k = e sin ω','Eccentricity','ω (degrees)']):
            if j==0:
                if col!=3:ax.axvline(0,label='O0 point mass',color='0.5',ls=':')
            else:
                lim=[(-.3,.3),(-.3,.3),(0,.35),(0,360)][col]
                ax.hist(v[:,col],bins=np.linspace(*lim,100),density=True,histtype='step',label=tag)
            ax.set_xlabel(name);ax.set_ylabel('Density')
    axes[0,0].legend(fontsize=8);fig.savefig(OUT/'orbital_priors.png',dpi=160);plt.close(fig)
    np.savez_compressed(OUT/'orbital_priors.npz',**saves)
    pd.DataFrame(rows).to_csv(OUT/'orbital_priors.csv',index=False)
if __name__=='__main__':run()

