"""Reparameterized exact posterior check for the wider imaging constraint.
Use a reversible chord/depth coordinate map and a frozen polynomial transport.
"""
import sys
import json
import numpy as np
from scipy.special import ndtr,ndtri
from koi98_gp_fit import Target,GP,OUT,BOUNDS,imaging_logratio,Transport,FixedProposal,mixture,diagnostics,jsonout,NAMES
from koi98_gp_prediction import chain
from time import perf_counter

def optical(x,inverse=False):
    v=np.atleast_2d(x).copy();f=1/(1+10**(-.4*(.44+.1*v[:,-4])))
    if inverse:
        lr=.5*(v[:,2]-np.log(f));r=np.exp(lr)
        frac2=1-np.exp(v[:,1])*r/(1+r)**2
        v[:,1]=ndtri(np.sqrt(np.clip(frac2,0,1)))
        v[:,2]=lr
    z=v[:,1];r=np.exp(v[:,2]);frac=ndtr(z)
    with np.errstate(divide='ignore',invalid='ignore'):
        jac=np.log(4*frac)-.5*z*z-.5*np.log(2*np.pi)-np.log1p(-frac**2)
        if not inverse:
            v[:,1]=2*np.log1p(r)+np.log1p(-frac**2)-np.log(r)
            v[:,2]=np.log(f)+2*np.log(r)
    return v,jac

class FastChart:
    # A pre-indexed evaluation of the repository's Triangular.basis polynomials.
    def __init__(self,x):
        import itertools
        self.chart=Transport(x);d=x.shape[1]
        self.ijk=[]
        for j in range(d):
            triples=[(j,j,j)]
            for degree in (1,2,3):
                triples.extend([(*t,*(j,)*(3-degree)) for t in itertools.combinations_with_replacement(range(j),degree)])
            self.ijk.append(np.array(triples).T)
    def inverse(self,z):
        c=self.chart;n,d=z.shape;x=np.empty_like(z);jac=np.full(n,-np.log(c.scale).sum())
        for j,(coef,reg) in enumerate(c.reg):
            ext=np.column_stack([np.clip(x[:,:j],-5,5),np.ones(n)])
            a,b,cc=self.ijk[j];B=ext[:,a]*ext[:,b]*ext[:,cc]
            w=np.clip(B@reg,-10,3);x[:,j]=B@coef+np.exp(w)*z[:,j];jac-=w
        return (x*c.scale+c.center)[:,np.argsort(c.order)],jac

def run(kernel,pilot_only=False):
    label=f'98_all_N{kernel}_image';seed=971475+kernel
    for path in OUT.glob(label+'_2*.json'):
        if json.loads(path.read_text())['passed']:return
    if pilot_only and (OUT/f'{label}_201800.json').exists():return
    # Use only fixed, identified pilot files. Both kernels inform proposal geometry.
    pool=[]
    for k in (1,2):
        for n in ([1500,102400] if k==1 else [1500]):
            f=OUT/f'98_all_N{k}_image_{n}.npz'
            if not f.exists() and n==102400:continue
            x=np.load(f)['x']
            x=x[:,::max(1,x.shape[1]//550)].reshape(-1,12)
            if k!=kernel:
                # Replace noise coordinates by draws representative of the target kernel.
                ref=np.load(OUT/f'98_all_N{kernel}_1500.npz')['x'].reshape(-1,12)
                x[:,-2:]=ref[np.linspace(0,len(ref)-1,len(x),dtype=int),-2:]
            pool.append(x)
    tic=perf_counter();rng=np.random.default_rng(seed);pool=np.concatenate(pool)
    v,j=optical(pool);chart=FastChart(v);z,_=chart.chart.transform(v)
    zz,ja=chart.inverse(z[:50]);back,_=optical(zz,True)
    np.testing.assert_allclose(back,pool[:50],atol=2e-7)
    np.testing.assert_allclose(ja,chart.chart.transform(zz)[1],atol=2e-7)
    center=z.mean(0);L=np.linalg.cholesky(np.cov(z.T))
    poolz=np.linalg.solve(L,(z-center).T).T
    global_prop=FixedProposal(*mixture(poolz,seed))
    gp=GP('98_all');target=gp.target;m=target.model
    def lp(u):
        mapped,j1=chart.inverse(center+u@L.T)
        x,j2=optical(mapped,True);ans=np.full(len(u),-np.inf)
        for j,row in enumerate(x):
            h=row[-2:]
            if not np.isfinite(row).all() or np.any(h<BOUNDS[:,0]) or np.any(h>BOUNDS[:,1]):continue
            try:
                v,p,l=target.decode(row[:-2])
                ans[j]=gp.logs(m.grid(v,p[8]),p[9],*np.exp(h),kernel).sum()+l+imaging_logratio(p)-j1[j]-j2[j]
            except (ValueError,OverflowError,FloatingPointError):continue
        return ans,x
    ids=np.argsort(pool[:,-4])[(np.array([.1,.35,.65,.9])*len(pool)).astype(int)]
    cur=poolz[ids].copy();lc,cx=lp(cur);records=[];accepted=np.zeros(3)
    for step in range(1,20001):
        move=(step-1)%3
        if move==0:
            cand=global_prop.sample(4,rng);ratio=global_prop.logpdf(cur)-global_prop.logpdf(cand)
        elif move==1:
            delta=poolz[rng.integers(len(poolz),size=4)]-poolz[rng.integers(len(poolz),size=4)]
            cand=cur+rng.choice([.25,.45,.8],size=(4,1))*delta;ratio=0.
        else:
            mask=rng.random(cur.shape)<rng.choice([.2,.5,.85])
            a=rng.choice([.45,.8,.97]);cand=np.where(mask,np.sqrt(1-a*a)*cur+a*rng.normal(size=cur.shape),cur)
            ratio=.5*(cand*cand-cur*cur).sum(1)
        ln,x=lp(cand);ok=np.log(rng.random(4))<ln-lc+ratio
        lc[ok]=ln[ok];cur[ok]=cand[ok];cx[ok]=x[ok];accepted[move]+=ok.sum()
        if step>300:records.append(cx.copy())
        if step not in (1800,3600,7200,12000,20000):continue
        x=np.stack(records,axis=1)
        p=np.array([np.r_[target.decode(row[:-2])[1],np.exp(row[-2:])] for row in x.reshape(-1,12)]).reshape(4,-1,12)
        R,E=diagnostics(np.concatenate([x,p],axis=2));n=200000+step
        info=dict(tag='98_all',label=label,kernel=kernel,steps=n,sweeps=step,seed=seed,seconds=perf_counter()-tic,
            names=NAMES+['amp_ppm','scale_min'],max_rhat=max(R),min_ess=min(E),rho_ess=E[12],passed=bool(max(R)<=1.01 and min(E)>=400),
            acceptance=(accepted/(4*step/3)).tolist(),chart='chord and diluted-depth optical coordinates',
            quantiles=np.quantile(p,[.025,.16,.5,.84,.975],axis=(0,1)).T.tolist())
        np.savez_compressed(OUT/f'{label}_{n}.npz',x=x,physical=p);jsonout(f'{label}_{n}.json',info)
        print(label,n,round(max(R),4),int(min(E)),flush=True)
        if info['passed'] or pilot_only:return
if __name__=='__main__':run(int(sys.argv[1]),'--pilot-only' in sys.argv)

