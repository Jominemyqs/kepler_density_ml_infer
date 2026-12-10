"""Quarter depth replication, conditional on templates fitted without Q4-Q7."""
import json
from types import SimpleNamespace
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import spearmanr
from koi1_fit import Model
from koi98_gp import GP
from koi98_scale import gram_likelihood
from stellar_observations import ROOT
OUT=ROOT/'results/stellar_followup'

def headers(m):
    source=pd.read_csv(ROOT/'data/metadata/quarterly_metadata.csv')
    source=source[(source.star_id==11446443)&(source.targettype.str.strip()=='short cadence')&(source.quarter!=5)].copy()
    extra=[]
    for p in sorted(OUT.glob('q5_*.header')):
        with p.open('rb') as stream:
            a=fits.Header.fromfile(stream);b=fits.Header.fromfile(stream)
        assert (a['KEPLERID'],a['QUARTER'],a['DATA_REL'])==(11446443,5,25)
        name='kplr011446443-'+p.stem.split('_')[1]+'_slc.fits'
        extra.append(dict(quarter=5,start_time=b['TSTART'],end_time=b['TSTOP'],crowdsap=b['CROWDSAP'],
                          flfrcsap=b['FLFRCSAP'],channel=a['CHANNEL'],season=a['SEASON'],
                          url='https://archive.stsci.edu/missions/kepler/lightcurves/0114/011446443/'+name))
    assert len(extra)==3
    pd.DataFrame(extra).to_csv(OUT/'q5_header_sources.csv',index=False)
    months=pd.concat([source,pd.DataFrame(extra)],ignore_index=True)
    t=(m.data['TIME']-m.data['DT'])[np.unique(m.event,return_index=True)[1]]
    values=[]
    for q,tc in zip(m.data['quarter'],t):
        a=months[(months.quarter==q)&(months.start_time<=tc)&(tc<=months.end_time)]
        if len(a)!=1:raise ValueError(f'ambiguous monthly aperture at {tc}')
        values.append(a[['crowdsap','flfrcsap']].iloc[0])
    return np.array(values).T

def projection():
    m=Model('O4');w=m.m;q=w.data['quarter']
    test=np.isin(q,[4,5,6,7])
    oot=(abs(w.data['DT'])>.75*w.fit.row['NEA_DURATION_HR']/24)&(~test[w.event])
    target=SimpleNamespace(model=w);gp=GP('1',oot,target);zero=np.zeros(len(w.t))
    def loss(z):
        a,t,s=np.exp(z);return -gram_likelihood(gp,zero,0,a,t,1,s)[0].sum()
    opt=minimize(loss,np.log([40,5,1]),method='Nelder-Mead',bounds=np.log([[1,250],[.5,30],[.75,1.25]]),
                 options={'xatol':1e-6,'fatol':1e-6})
    if not opt.success:raise RuntimeError(opt.message)
    amp,tau,s=np.exp(opt.x)
    (OUT/'quarter_noise.json').write_text(json.dumps(dict(amp_ppm=amp,tau_min=tau,scale=s,n=int(oot.sum())),indent=2))
    gp=GP('1',target=target);gp.args[2]=np.ascontiguousarray(s*gp.args[2])
    path=OUT/'mh_O4_omit4to7.npz'
    assert json.loads(path.with_suffix('.json').read_text())['passed']
    c=np.load(path);rho=c['physical'][:,:,0].ravel();x=c['native'];x=x.reshape(-1,x.shape[-1])
    crowd,through=headers(w);rows=[]
    active=w.active.copy()
    for label,pct in [('central',50),('low',16),('high',84),('extra_order',50)]:
        idx=np.argsort(rho)[round((len(rho)-1)*pct/100)]
        v,p,_=m.decode(x[idx],False);grid=w.grid(v,p[8])
        w.active=active.copy() if label!='extra_order' else np.arange(4)[None,:]<=np.minimum(w.data['order']+1,3)[:,None]
        _,a,g=gp.terms(grid,amp,tau,1)
        if np.any(g<=0):raise ValueError('event lacks a depth measurement')
        rows.append(pd.DataFrame(dict(template=label,epoch=w.data['epoch'],quarter=q,roll_class=q%4,holdout=test,
                    order=w.data['order'],points=np.bincount(w.event),crowdsap=crowd,flfrcsap=through,
                    depth_offset=a/g,formal_sd=1/np.sqrt(g),template_rho=p[0])))
    w.active=active
    pd.concat(rows).to_csv(OUT/'event_depths.csv',index=False)

def marginal(y,noise_var,X):
    # X columns already include Gaussian prior standard deviations.
    weights=1/noise_var
    prec=np.eye(X.shape[1])+(X.T*weights)@X
    rhs=X.T@(weights*y)
    return -.5*(np.sum(np.log(2*np.pi*noise_var)+weights*y*y)+np.linalg.slogdet(prec)[1]-rhs@np.linalg.solve(prec,rhs))

def design(q,crowd,train,kind):
    base=np.ones((len(q),1))*.03
    off=np.zeros(len(q))
    if kind in ('roll','roll_quarter'):
        base=np.c_[base,.01*(q[:,None]%4==np.arange(4))]
    if kind=='crowding':
        off=crowd/np.mean(crowd[train])-1
    return base,off

def evidence(data,kind,n=80):
    q=data.quarter.to_numpy();train=~data.holdout.to_numpy()
    y=data.depth_offset.to_numpy();err=data.formal_sd.to_numpy()
    X,off=design(q,data.crowdsap.to_numpy(),train,kind)
    # Equal midpoint weights under uniform log-scale priors. For C0/C1/C2 only sd varies.
    sd=np.exp(-8+(np.arange(n)+.5)*6/n)
    taus=np.exp(-9+(np.arange(n)+.5)*6/n) if kind=='roll_quarter' else [0.]
    masks=[train,np.ones(len(q),bool)]+[train|(q==k) for k in np.unique(q[~train])]
    quarters=q[:,None]==np.unique(q)
    logs=[]
    for tau in taus:
        B=np.c_[X,tau*quarters] if tau else X
        for s in sd:
            var=err*err+s*s
            logs.append([marginal((y-off)[ix],var[ix],B[ix]) for ix in masks])
    logz=logsumexp(logs,axis=0)-np.log(len(logs))
    return logz[1:]-logz[0]

def run():
    projection();events=pd.read_csv(OUT/'event_depths.csv')
    rows=[];qrows=[]
    for lab,d in events.groupby('template'):
        for q,g in d.groupby('quarter'):
            y=g.depth_offset.to_numpy();wt=1/(g.formal_sd.to_numpy()**2+.0034**2)
            val=np.average(y,weights=wt)
            omit=(np.sum(wt*y)-wt*y)/(np.sum(wt)-wt)
            qrows.append(dict(template=lab,quarter=q,events=len(y),roll_class=q%4,crowdsap=g.crowdsap.mean(),
                         flfrcsap=g.flfrcsap.mean(),points_med=g.points.median(),poly_order_mean=g.order.mean(),
                         depth=val,median=np.median(y),delete_one_shift=max(abs(omit-val)),se=np.std(y,ddof=1)/np.sqrt(len(y))))
        d=d[d.quarter!=0]
        for kind in ['constant','crowding','roll','roll_quarter']:
            fit=evidence(d,kind)
            rows.append(dict(template=lab,model=kind,block=fit[0],**dict(zip(['Q4','Q5','Q6','Q7'],fit[1:]))))
    scores=pd.DataFrame(rows)
    scores['gain']=scores.block-scores.groupby('template').block.transform('first')
    scores.to_csv(OUT/'quarter_scores.csv',index=False)
    summary=pd.DataFrame(qrows);summary.to_csv(OUT/'quarter_means.csv',index=False)
    g=summary[(summary.template=='central')&(summary.quarter!=0)].copy()
    cor=[]
    for col in ['crowdsap','flfrcsap','points_med','poly_order_mean','quarter']:
        for center in [False,True]:
            x=g[col];y=g.depth
            if center:
                x=x-x.groupby(g.roll_class).transform('mean');y=y-y.groupby(g.roll_class).transform('mean')
            cor.append(dict(variable=col,within_roll=center,spearman=spearmanr(x,y).statistic))
    pd.DataFrame(cor).to_csv(OUT/'quarter_associations.csv',index=False)
    fig,ax=plt.subplots(figsize=(8.3,4.2),layout='constrained')
    for k,subset in g.groupby('roll_class'):
        ax.errorbar(subset.quarter,100*subset.depth,100*subset.se,fmt='o',label=f'Q mod 4 = {k}')
    ax.axvspan(3.6,7.4,color='.92',zorder=-1,label='Replication block')
    cal=events[(events.template=='central')&(~events.holdout)&(events.quarter!=0)]
    ax.plot(g.quarter,100*(g.crowdsap/cal.crowdsap.mean()-1),'k--',lw=1,label='Relative catalog crowding')
    ax.set(xlabel='Kepler quarter',ylabel='Depth offset (% of template depth)',xticks=g.quarter)
    ax.legend(ncol=3,fontsize=8);fig.savefig(OUT/'quarter_depths.png',dpi=170);plt.close(fig)
if __name__=='__main__':run()

