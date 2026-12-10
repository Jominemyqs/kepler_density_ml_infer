"""Recover conditional posterior draws of the random effects after marginalization."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from koi98_window import OUT, LEVELS
from koi98_window_mcmc import Target
from koi98_window_validate import samples

def extract():
    tag='98_all';info,x,p=samples(tag)
    target=Target(tag);m=target.model
    draws=[];rng=np.random.default_rng(598120)
    for group in x:
        for j in rng.choice(len(group),160,replace=False):
            v,physical,_=target.decode(group[j]);sd=physical[-1];grid=m.grid(v,physical[8])
            sums=m.base.copy()
            m.update(len(m.event),m.event,m.index,m.alpha,m.u,m.w,m.y,grid,sums)
            G=np.repeat(np.eye(5)[None,:,:],m.n,axis=0)
            G[:,:4,:4]+=.05**2*sums[:,m.product]*m.active[:,:,None]*m.active[:,None,:]
            G[:,:4,4]=.05*sd*sums[:,11:15]*m.active
            G[:,4,:4]=G[:,:4,4]
            G[:,4,4]+=sd**2*sums[:,17]
            right=np.c_[.05*sums[:,7:11]*m.active,sd*sums[:,16]]
            mean=np.linalg.solve(G,right[...,None])
            noise=np.linalg.solve(np.linalg.cholesky(G).transpose(0,2,1),rng.normal(size=(m.n,5,1)))
            draws.append((mean+noise)[:,:,0]*np.array([.05,.05,.05,.05,sd]))
    a=np.array(draws)
    table=[]
    for j,e in enumerate(m.data['epoch']):
        row=dict(epoch=e,quarter=m.data['quarter'][j],order=m.data['order'][j])
        for k,name in enumerate(['baseline_offset','linear','quadratic','cubic','relative_depth']):
            if k>row['order'] and k!=4:continue
            for q,value in zip(('q025','q16','q50','q84','q975'),np.quantile(a[:,j,k],LEVELS)):
                row[name+'_'+q]=value
        table.append(row)
    df=pd.DataFrame(table)
    df.to_csv(OUT/'event_effects.csv',index=False)
    fig,ax=plt.subplots(figsize=(9,3.8),layout='constrained')
    for q,g in df.groupby('quarter'):
        ax.errorbar(g.epoch,g.relative_depth_q50*100,
            yerr=np.vstack([g.relative_depth_q50-g.relative_depth_q16,g.relative_depth_q84-g.relative_depth_q50])*100,
            fmt='.',lw=.8,ms=3,color=('steelblue' if q%2 else 'darkcyan'))
    sd=np.median(p[:,:,-1])*100
    ax.axhspan(-sd,sd,color='.8',alpha=.25,label='Population ±1 posterior-median SD')
    ax.axhline(0,color='.4',lw=.6);ax.legend(fontsize=8)
    ax.set(xlabel='Transit epoch',ylabel='Event depth offset (% of mean depth)')
    fig.savefig(OUT/'event_depths.png',dpi=160);plt.close(fig)
if __name__=='__main__':extract()
