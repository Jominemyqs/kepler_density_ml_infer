"""Locate the late-block event-depth discrepancy conditional on the frozen O4 OU model."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2
from types import SimpleNamespace
from koi1_fit import Model,OUT
from koi98_gp import GP
from koi98_scale import normalized

def run():
    t=Model('O4');m=t.m;gp=GP('1',target=SimpleNamespace(model=m))
    noise=json.loads((OUT/'ou_oot.json').read_text())
    gp.args[2]=np.ascontiguousarray(gp.args[2]*noise['s'])
    d=np.load(OUT/'ou_O4_train.npz')
    prob=normalized(d['logweight'].ravel());z=d['native'];z=z.reshape(-1,z.shape[-1])
    groups=m.data['quarter'];rows=[]
    per_q={}
    for j in np.searchsorted(np.cumsum(prob),(np.arange(256)+.5)/256):
        v,p,_=t.decode(z[j],False);g=m.grid(v,p[8])
        _,rhs,precision=gp.terms(g,noise['amp'],noise['tau'],1)
        proj=rhs/np.sqrt(precision*(1+p[9]**2*precision))
        for q in np.unique(groups[~t.mask]):
            x=proj[groups==q]
            per_q.setdefault(int(q),[]).append([np.mean(x),np.mean(x*x),chi2.sf(x@x,len(x))])
    for q,records in per_q.items():
        n=sum(groups==q);a=np.array(records)
        rows.append(dict(quarter=q,events=n,mean_signed_projection=np.median(a[:,0]),
                         mean_square=np.median(a[:,1]),q05=np.quantile(a[:,1],.05),q95=np.quantile(a[:,1],.95),
                         null_lo=chi2.ppf(.025,n)/n,null_hi=chi2.ppf(.975,n)/n,tail=np.mean(a[:,2])))
    df=pd.DataFrame(rows);df.to_csv(OUT/'heldout_quarter_depth.csv',index=False)
    fig,ax=plt.subplots(figsize=(6.3,3.6),layout='constrained')
    q=df.quarter
    ax.vlines(q,df.null_lo,df.null_hi,color='.78',linewidth=9,label='95% replicate range')
    ax.vlines(q,df.q05,df.q95,color='C0',linewidth=2,label='90% over training posterior')
    ax.scatter(q,df.mean_square,color='C0',s=18)
    ax.axhline(1,color='.4',ls=':');ax.set(xticks=q,xlabel='Held-out observing quarter',ylabel='Mean squared standardized depth projection')
    ax.legend(fontsize=8);fig.savefig(OUT/'heldout_quarter_depth.png',dpi=160);plt.close(fig)
if __name__=='__main__':run()

