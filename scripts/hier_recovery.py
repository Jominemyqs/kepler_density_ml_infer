"""Known-truth LC density coverage under event, quarter and bounded OU effects."""
import sys
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from hier_events import OUT,identify,paths,EventTarget,quarters,MIX,NOISE,SCALES,FRACTIONS
from lc_recovery import curve
from lc_design import axis
from model import scaled_axis


def design(host):
    src,_,k,_=identify(host)
    with paths(src):fit=EventTarget(k,'full')
    w=fit.win;p=fit.host.planets[0]
    q=quarters(fit)
    eligible=[i for i in np.unique(q) if sum(q==i)>=4]
    if len(eligible)<2:raise ValueError('two quarters with four events required')
    events=[]
    for j,quarter in enumerate([eligible[0],eligible[-1]]):
        ids=np.flatnonzero(q==quarter)
        for e in ids[np.linspace(0,len(ids)-1,4,dtype=int)]:
            mask=w.event==e;t=w.data['DT'][mask];s=w.data['FLUX_ERR'][mask]
            B=w.u[mask,None]**np.arange(4)*w.active[e]
            events.append((int(w.data['epoch'][e]),j,t,s,B))
    return p,events,np.median(w.data['FLUX_ERR'])


def covariance(t,s,formal,noise):
    amp,tau=NOISE[noise]
    return np.diag(s*s)+(amp*formal)**2*np.exp(-abs(t[:,None]-t)*1440/tau)


def simulate(p,events,formal,lo,hi,n,rng):
    logr=rng.uniform(lo,hi,n);b=rng.choice([.25,.75],n);sd=np.exp(rng.uniform(-8,-2,n))
    zq=rng.normal(size=(2,n));data={m:[] for m in MIX}
    hs={m:rng.choice(ix,n,p=pi) for m,(ix,pi) in MIX.items()}
    for _,j,t,s,B in events:
        f=np.array([curve(t,p,r,bi) for r,bi in zip(logr,b)])
        z=rng.normal(size=(n,4));zdep=rng.normal(size=n);eps=rng.normal(size=f.shape)
        for m,h in hs.items():
            scale=np.array(SCALES)[h%6//2]
            trend=z*scale[:,None];trend[:,0]=z[:,0]*.05
            frac=np.array(FRACTIONS)[h%2]
            y=f*(1+(sd*(np.sqrt(frac)*zq[j]+np.sqrt(1-frac)*zdep))[:,None])+(1+f)*(trend@B.T)
            for i in np.unique(h//6):
                sel=h//6==i
                y[sel]+=eps[sel]@np.linalg.cholesky(covariance(t,s,formal,i)).T
            data[m].append(y)
    return logr,b,sd,[np.concatenate(ys) for ys in zip(*data.values())]


def infer(p,events,formal,lo,hi,ys,nr,ns):
    edges=np.linspace(lo,hi,nr+1);rg=(edges[:-1]+edges[1:])/2
    v=np.exp(2*(-8+6*(np.arange(ns)+.5)/ns))[None,:,None]
    n=ys[0].shape[0]
    logmass={m:np.full((nr,n),-np.inf) for m in MIX}
    prior={m:dict(zip(ix,pi)) for m,(ix,pi) in MIX.items()}
    for impact in [.25,.75]:
        curves=[np.array([curve(t,p,l,impact) for l in rg]) for _,_,t,_,_ in events]
        for noise in range(len(NOISE)):
            for js,scale in enumerate(SCALES):
                terms=[]
                for (_,q,t,s,B),y,d in zip(events,ys,curves):
                    U=(1+d[:,:,None])*B*np.array([.05,scale,scale,scale])
                    L=np.linalg.cholesky(covariance(t,s,formal,noise)+U@U.transpose(0,2,1))
                    inv=np.linalg.inv(L)
                    res=inv@(y.T[None,:,:]-d[:,:,None])
                    z=(inv@d[:,:,None])[:,:,0]
                    base=(res**2).sum(1)+2*np.log(np.diagonal(L,axis1=1,axis2=2)).sum(1)[:,None]
                    terms.append((q,base,np.einsum('gi,gic->gc',z,res),(z*z).sum(1)))
                for jf,frac in enumerate(FRACTIONS):
                    ll=np.zeros((nr,ns,n))
                    for q in [0,1]:
                        A=np.zeros_like(ll);G=np.zeros((nr,ns,1))
                        for jq,base,c,g in terms:
                            if jq!=q:continue
                            den=1+v*(1-frac)*g[:,None,None]
                            ll-=.5*(base[:,None,:]+np.log(den)-v*(1-frac)*c[:,None,:]**2/den)
                            A+=c[:,None,:]/den;G+=g[:,None,None]/den
                        den=1+v*frac*G
                        ll-=.5*(np.log(den)-v*frac*A**2/den)
                    a=logsumexp(ll,axis=1)
                    h=noise*6+js*2+jf
                    for m in MIX:
                        if h in prior[m]:logmass[m]=np.logaddexp(logmass[m],a+np.log(prior[m][h]))
    out={}
    for m,logw in logmass.items():
        cdf=np.vstack([np.zeros(n),np.exp(logw-logsumexp(logw,axis=0)).cumsum(0)])
        out[m]=np.array([10**np.interp([.025,.16,.5,.84,.975],c,edges) for c in cdf.T])
    return out


def run(host,n=96):
    p,events,formal=design(host);P=p['NEA_PERIOD']
    center=3*np.log10(axis(P,p['NEA_DURATION_HR']/24,.5,p['NEA_ROR'])/scaled_axis(0,P))
    lo,hi=center-.22,center+.22
    truth,b,sd,y=simulate(p,events,formal,lo,hi,n,np.random.default_rng(271830+host))
    post=infer(p,events,formal,lo,hi,y,241,32)
    ids=np.concatenate([np.arange(8)+j*n for j in range(3)])
    fine=infer(p,events,formal,lo,hi,[a[ids] for a in y],481,64)
    rows=[];check=[]
    for model,arr in post.items():
        a=fine[model];w=a[:,3]-a[:,1]
        check.append(dict(host=host,model=model,n=len(ids),max_shift_halfwidth=max(2*abs(a[:,2]-arr[ids,2])/w),
            max_relative_width=max(abs((arr[ids,3]-arr[ids,1])/w-1))))
        for i,z in enumerate(arr):
            j=i%n;r=10**truth[j]
            rows.append(dict(host=host,generator=list(MIX)[i//n],fit=model,case=j,rho=r,b=b[j],sd=sd[j],
                q025=z[0],q16=z[1],q50=z[2],q84=z[3],q975=z[4],inside68=z[1]<=r<=z[3],
                inside95=z[0]<=r<=z[4],width=z[3]-z[1],epochs=' '.join(str(e[0]) for e in events)))
    pd.DataFrame(rows).to_csv(OUT/f'recovery_{host}.csv',index=False)
    pd.DataFrame(check).to_csv(OUT/f'quadrature_{host}.csv',index=False)

if __name__=='__main__':run(int(sys.argv[1]))

