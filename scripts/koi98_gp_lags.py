"""Quarter-block predictive lag spectra using a common OOT-only residual operator."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from koi98_gp import GP,OUT,Target
from koi98_gp_prediction import chain,draw
from koi98_gp_acf import LAGS
from koi98_gp_results import COLORS,KERNEL

def run():
    results=[]
    for block in range(1,4):
        tag=f'98_omit{block}';t=Target(tag);m=t.model
        mask=~t.mask[m.event] & (np.abs(m.data['DT'])>.75*m.fit.row['NEA_DURATION_HR']/24)
        gp=GP(tag,mask,t);time=m.data['DT'][mask];sig=gp.args[2]
        groups=[];pair={l:[[],[]] for l in LAGS}
        for j in gp.events:
            idx=np.flatnonzero(gp.event==j)
            B=np.polynomial.polynomial.polyvander(gp.args[3][idx],m.data['order'][j])/sig[idx,None]
            Q=np.linalg.qr(B,mode='reduced')[0];groups.append((idx,Q))
            c=np.rint((time[idx]-time[idx[0]])*86400/58.8488).astype(int)
            for l in LAGS:
                a,b=np.intersect1d(c+l,c,return_indices=True)[1:]
                pair[l][0].extend(idx[a]);pair[l][1].extend(idx[b])
        pairs=[(np.array(pair[l][0]),np.array(pair[l][1])) for l in LAGS]
        def measure(z):
            for idx,Q in groups:z[idx]-=Q@(Q.T@z[idx])
            return np.array([np.sum(z[a]*z[b])/np.sqrt(np.sum(z[a]**2)*np.sum(z[b]**2)) for a,b in pairs])
        measured=measure(gp.args[4]/sig)
        for k in range(3):
            rng=np.random.default_rng(34833+17*block+k)
            if k:
                _,c=chain(f'{tag}_N{k}');h=c['physical'][:,:,-2:].reshape(-1,2)
            rep=[]
            for trial in range(200):
                z=rng.normal(size=len(time))
                if k:
                    amp,tau=h[rng.integers(len(h))];z+=draw(gp,amp,tau,k,rng)/sig
                rep.append(measure(z))
            rep=np.array(rep);bands=np.quantile(rep,[.025,.5,.975],axis=0)
            for i,l in enumerate(LAGS):
                results.append(dict(block=block,kernel=k,lag=int(l),obs=measured[i],
                                    lo=bands[0,i],pred=bands[1,i],hi=bands[2,i]))
    df=pd.DataFrame(results);df.to_csv(OUT/'holdout_lag_spectrum.csv',index=False)
    fig,axes=plt.subplots(1,3,sharey=True,figsize=(11,3.5),layout='constrained')
    for b,ax in enumerate(axes,1):
        for k in range(3):
            v=df[(df.block==b)&(df.kernel==k)];ax.plot(v.lag*.9808,v.pred,color=COLORS[k],label=KERNEL[k],lw=1)
            ax.fill_between(v.lag*.9808,v.lo,v.hi,color=COLORS[k],alpha=.1)
        ax.plot(v.lag*.9808,v.obs,'k.-',label='Observed',lw=.8);ax.set(xlabel='Lag (min)',title=['Q3–6','Q7–9','Q10–13'][b-1])
    axes[0].set_ylabel('OOT autocorrelation');axes[0].legend(fontsize=7);fig.savefig(OUT/'holdout_acf.png',dpi=165);plt.close(fig)
if __name__=='__main__':run()

