"""Conditional physical checks on the same raw, folded and depth coordinates as the pilot."""
import sys
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor,cho_solve
from scipy.stats import chi2
from hier_events import (OUT, MIX, NOISE,SCALES,FRACTIONS,Block,identify,quarters,
                         paths,EventTarget,Prediction,reduce_events)


def noise_block(t,s,mask,oot,amp,tau):
    # Factor only exposure-level noise. Fit physical/quarter effects separately.
    ii=np.flatnonzero(mask);oo=np.flatnonzero(oot)
    def kernel(i,j):
        return amp**2*np.exp(-abs(t[i,None]-t[j])*1440/tau)
    R=kernel(ii,ii)+np.diag(s[ii]**2)
    O=cho_factor(kernel(oo,oo)+np.diag(s[oo]**2))
    A=cho_solve(O,kernel(oo,ii)).T
    D=R-A@kernel(oo,ii)
    return A,D,cho_factor(D),O


class Check:
    def __init__(self,fit,test):
        self.fit=Block(fit);self.test=test;self.q=quarters(test)
        self.pp=Prediction(test)
        w=test.win
        self.formal=np.median(fit.win.data['FLUX_ERR'])
        self.groups=[];self.cache={}
        bins=w.data['bin'][self.pp.inner];occupied=np.unique(bins)
        self.nb=len(occupied)
        den=np.bincount(np.searchsorted(occupied,bins),weights=w.data['FLUX_ERR'][self.pp.inner]**-2)
        for e in np.unique(w.event[self.pp.inner]):
            ids=np.flatnonzero(w.event==e)
            inn=self.pp.inner[ids];oot=self.pp.oot[ids]
            t=w.data['DT'][ids];s=w.data['FLUX_ERR'][ids]
            b=np.searchsorted(occupied,w.data['bin'][ids][inn])
            weights=s[inn]**-2/den[b]
            W=np.zeros((self.nb,len(b)))
            W[b,np.arange(len(b))]=weights
            self.groups.append((e,ids,inn,oot,t,s,W))

    def run(self,x,h):
        noise=h//6;scale=SCALES[(h%6)//2];frac=FRACTIONS[h%2]
        amp,tau=NOISE[noise]
        fit=self.fit.target;v,phy,_=fit.decode(x);sd=phy[-1]
        g,ld=self.fit.gp.moments(fit.win.grid(v[0],phy[3]),amp*self.formal*1e6,tau,1)
        _,a,G=reduce_events(g,ld,fit.win.active,sd,self.fit.q,scale,frac)
        var=sd**2*frac/(1+sd**2*frac*G)
        qmean=var*a
        f,B,_=self.pp.fields(x)
        if np.any(abs(f[self.pp.oot])>1e-10):return None
        B=B*np.array([1.,scale/.05,scale/.05,scale/.05])
        y=self.test.win.y
        Q=0.;proj=0.;n=0;rank=0;As=np.zeros(len(G));Gs=As.copy()
        rbar=np.zeros(self.nb);K=np.zeros((self.nb,self.nb));F=np.zeros((len(G),self.nb))
        for e,ids,inn,oot,t,s,W in self.groups:
            key=(e,noise)
            if key not in self.cache:
                A,D,L,O=noise_block(t,s,inn,oot,amp*self.formal,tau)
                self.cache[key]=(A,L,O,W@D@W.T)
            A,L,O,K0=self.cache[key]
            oi=ids[oot];ii=ids[inn];q=self.q[e]
            Bo=B[oi];Bi=B[ii]-A@Bo
            V=np.linalg.inv(np.eye(4)+Bo.T@cho_solve(O,Bo))
            mu=V@(Bo.T@cho_solve(O,y[oi]))
            d=f[ii]
            r=y[ii]-d*(1+qmean[q])-A@y[oi]-Bi@mu
            X=np.column_stack([Bi@np.linalg.cholesky(V),d*sd*np.sqrt(1-frac)])
            Z=np.column_stack([r,d])
            Ri=cho_solve(L,np.column_stack([Z,X]))
            S=Z.T@Ri[:,:2];H=X.T@Ri[:,:2]
            S-=H.T@np.linalg.solve(np.eye(5)+X.T@Ri[:,2:],H)
            Q+=S[0,0];As[q]+=S[1,0];Gs[q]+=S[1,1];n+=len(r)
            if S[1,1]>1e-12:proj+=S[1,0]**2/S[1,1];rank+=1
            rbar+=W@r
            WX=W@X
            K+=K0+WX@WX.T;F[q]+=W@d
        change=np.sum(var*As*As/(1+var*Gs))
        fold=rbar@np.linalg.solve(K+(F.T*var)@F,rbar)
        return [chi2.sf(Q-change,n),chi2.sf(fold,self.nb),chi2.sf(proj-change,rank)]


def run(host,label=None):
    label=label or host
    source,row,k,_=identify(host)
    bridge=np.load(OUT/f'bridge_{label}.npz')
    weights=np.load(OUT/f'weights_{label}.npz')
    with paths(source):c=Check(EventTarget(k,'full'),EventTarget(k,'full','test'))
    rows=[]
    for model,(ix,_) in MIX.items():
        if model not in weights:continue
        w=weights[model].ravel();rng=np.random.default_rng(2291+host)
        samples=np.searchsorted(w.cumsum(),(np.arange(96)+rng.random(96))/96)
        cache={};vals=[]
        for i,j in zip(*np.unravel_index(samples,(len(bridge['x']),len(ix)))):
            key=(i,ix[j])
            if key not in cache:cache[key]=c.run(bridge['x'][i],ix[j])
            if cache[key] is not None:vals.append(cache[key])
        rec=dict(host=host,model=model,draws=96,flat=len(vals))
        if len(vals):
            for n,val in zip(['raw','fold','depth'],np.mean(vals,axis=0)):rec[n]=val
        rows.append(rec)
    pd.DataFrame(rows).to_csv(OUT/f'ppc_{label}.csv',index=False)

if __name__=='__main__':run(int(sys.argv[1]),*sys.argv[2:])

