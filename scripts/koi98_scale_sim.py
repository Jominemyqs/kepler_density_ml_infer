"""Repeated known-noise injections on identical full OOT event designs."""
import sys
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import binomtest
from koi98_scale import OUT,GP,Target,LIMIT,quantiles,normalized
from koi98_gp_prediction import draw
from koi98_gp_sim import whiten
from koi98_scale_oot import summarize

def axis(lo,hi,n):
    x=np.linspace(np.log(lo),np.log(hi),n+1)
    return np.exp((x[:-1]+x[1:])/2)

class LogCellMarginal:
    """Quantiles of cell masses, uniform within each supplied log interval."""
    def __init__(self, lower, upper):
        self.width=upper-lower
        if np.any(self.width<=0):
            raise ValueError('empty marginal cell')
        edges,indices=np.unique(np.r_[lower,upper],return_inverse=True)
        self.edges=edges
        self.start,self.stop=np.split(indices,2)

    def quantiles(self, mass):
        density=mass/self.width
        jump=(np.bincount(self.start,density,minlength=len(self.edges))
              -np.bincount(self.stop,density,minlength=len(self.edges)))
        increments=np.maximum(0,np.cumsum(jump)[:-1])*np.diff(self.edges)
        cdf=np.r_[0.,np.cumsum(increments)]
        return np.exp(np.interp([.025,.16,.5,.84,.975],cdf/cdf[-1],self.edges))

def run(k,fine=False):
    t=Target('98_all');m=t.model
    chosen=np.linspace(0,m.n-1,8).round().astype(int)
    mask=np.isin(m.event,chosen)&(np.abs(m.data['DT'])>.75*m.fit.row['NEA_DURATION_HR']/24)
    gp=GP(t.tag,mask,t);sig=gp.args[2];rng=np.random.default_rng(38141+k)
    truth=[(.96,80.,10.),(.96,80.,.55),(.96,10.,10.)]
    groups=['resolved','near_cadence','low_amplitude'];reps=32
    events=[]
    for e in chosen:
        ix=np.flatnonzero(gp.event==e)
        B=.05*np.polynomial.polynomial.polyvander(gp.args[3][ix],m.data['order'][e])
        events.append((ix,B))
    y=[]
    for s,a,tau in truth:
        for _ in range(reps):
            g=draw(gp,a,tau,k,rng)+rng.normal(size=len(sig))*sig*s
            for ix,B in events:g[ix]+=B@rng.normal(size=B.shape[1])
            y.append(g)
    y=np.array(y).T
    if fine:
        y=y[:,np.concatenate([np.arange(i*reps,i*reps+6) for i in range(3)])]
        reps=6
    suffix='_fine' if fine else ''
    S=axis(.75,1.25,180 if fine else 120)
    A=axis(1/1.25,250/.75,108 if fine else 72)
    T=axis(.5,30,60 if fine else 40)
    s2=S**2
    # Log likelihood in (s, a/s, tau). The Jacobian in log coordinates is one.
    ll=np.zeros((len(A),len(T),len(S),len(y.T)),dtype=np.float32)
    offset=None
    for ai,ratio in enumerate(A):
        for ti,tau in enumerate(T):
            likelihood=np.zeros((len(S),y.shape[1]))
            for ix,B in events:
                w,ld=whiten(np.column_stack([B,y[ix]]),gp.gap[ix],sig[ix],k,ratio,tau)
                F,Y=w[:,:B.shape[1]],w[:,B.shape[1]:]
                eig,V=np.linalg.eigh(F.T@F);proj=(F@V/np.sqrt(eig)).T@Y
                remaining=np.sum(Y*Y,axis=0)-np.sum(proj*proj,axis=0)
                denom=s2[:,None]+eig
                likelihood-=.5*((ld+(len(ix)-len(eig))*np.log(s2)+np.log(denom).sum(1))[:,None]
                                 +remaining[None,:]/s2[:,None]+(1/denom)@(proj**2))
            if offset is None:offset=likelihood[len(S)//2].copy()
            ll[ai,ti]=(likelihood-offset).astype(np.float32)
    aa,tt,ss=np.meshgrid(A,T,S,indexing='ij')
    phys=np.column_stack([ss.ravel(),(aa*ss).ravel(),tt.ravel()])
    # Midpoint quadrature in log s, log(a/s), log tau, retaining partial
    # amplitude cells at each s. Integrate marginal quantiles through cells.
    widths=np.log([S[1]/S[0],A[1]/A[0],T[1]/T[0]])
    lower=np.log(phys)-widths/2;upper=np.log(phys)+widths/2
    lower[:,1]=np.maximum(lower[:,1],0.)
    upper[:,1]=np.minimum(upper[:,1],np.log(250.))
    valid=upper[:,1]>lower[:,1]
    indices=np.flatnonzero(valid);x=phys[indices]
    area=np.log((upper[indices,1]-lower[indices,1])/widths[1])
    marginals=[LogCellMarginal(lower[indices,j],upper[indices,j]) for j in range(3)]
    x[:,1]=np.exp(.5*(lower[indices,1]+upper[indices,1]))
    rows=[];first={}
    flat=ll.reshape(-1,y.shape[1]);parnames=['s','a','tau']
    for i in range(y.shape[1]):
        for prior,tilt in [('base',0.),('linear_a_tau',np.log(x[:,1]*x[:,2]))]:
            w=normalized(flat[indices,i].astype(float)+area+tilt)
            cv=np.cov(x.T,aweights=w);corr=cv[0,1]/np.sqrt(cv[0,0]*cv[1,1])
            if i%reps==0 and prior=='base':
                first[groups[i//reps]]=x[rng.choice(len(x),5000,p=w)]
            for j,(name,marginal) in enumerate(zip(parnames,marginals)):
                q=marginal.quantiles(w)
                true=truth[i//reps][j]
                rows.append(dict(kernel=k,case=i%reps,regime=groups[i//reps],prior=prior,param=name,truth=true,
                    median=q[2],lo68=q[1],hi68=q[3],lo95=q[0],hi95=q[4],corr_sa=corr,events=len(events),n_points=len(sig)))
    df=pd.DataFrame(rows);df.to_csv(OUT/f'synthetic_N{k}{suffix}.csv',index=False)
    np.savez_compressed(OUT/f'synthetic_examples_N{k}{suffix}.npz',**first,epochs=m.data['epoch'][chosen])
    print('synthetic N',k,'events',chosen,'points',len(sig),flush=True)
if __name__=='__main__':run(int(sys.argv[1]),'--fine' in sys.argv)

