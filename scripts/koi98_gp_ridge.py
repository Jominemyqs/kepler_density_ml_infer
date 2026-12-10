"""Reversible dilution moves preserving leading small-planet shape coefficients.
The exact finite-planet GP likelihood corrects every move. Global native/chart
proposals retain support for grazing configurations outside this local chart.
"""
import sys,json
from time import perf_counter
import numpy as np
from scipy.special import ndtr,ndtri,expit
from koi98_gp_fit import GP,OUT,BOUNDS,imaging_logratio,FixedProposal,mixture,diagnostics,NAMES,jsonout
from koi98_gp_image import optical,FastChart

def chart_ridge(x,inverse=False):
    a=x.copy();inds=[1,2,4,5,8];z,lr,c,d,h=a[inds];r=np.exp(lr)
    if inverse:
        chord=np.exp(z)*r;b2=(1+r)**2-chord
        if not 0<b2<1:raise ValueError('partial/full contact')
        mu=np.sqrt(1-b2);coef=np.array([c,d/mu,h/mu**2]);total=sum(coef)
        if total<=0:raise ValueError('intensity')
        u1=(coef[1]+2*coef[2])/total;u2=-coef[2]/total
        root=u1+u2
        if not 0<root<1:raise ValueError('limb')
        q2=u1/(2*root);f=(coef[0]+2*coef[1]/3+coef[2]/2)/r**2
        if not (0<q2<1 and 0<f<1):raise ValueError('support')
        z,c,d,h=ndtri(np.sqrt(b2)/(1+r)),ndtri(root**2),ndtri(q2),(2.5*np.log10(f/(1-f))-.44)/.1
        a[inds]=z,lr,c,d,h
    frac=ndtr(z);b=(1+r)*frac
    if not 0<b<1:raise ValueError('nongrazing move')
    mu=np.sqrt(1-b*b);root=np.sqrt(ndtr(c));q2=ndtr(d);u1=2*root*q2;u2=root-u1
    f=expit(.4*np.log(10)*(.44+.1*h));S=f*r*r;norm=1-u1/3-u2/6
    lj=(np.log(2*frac/(1-frac**2))+3*np.log(mu)+2*np.log(S)+2*lr-3*np.log(norm)+
        np.log(.04*np.log(10)*f*(1-f))-.5*(z*z+c*c+d*d)-1.5*np.log(2*np.pi))
    if not inverse:
        a[inds]=np.log((1+r)**2*(1-frac**2)/r),lr,S*(1-root)/norm,S*(u1+2*u2)*mu/norm,-S*u2*mu**2/norm
    return a,lj

def run(k):
    label=f'98_all_N{k}_image';seed=99283+k;rng=np.random.default_rng(seed)
    if any(json.loads(p.read_text())['passed'] for p in OUT.glob(label+'_3*.json')):return
    src=[]
    for ker in (1,2):
        for step in ([102400,201800] if ker==1 else [1500,201800]):
            x=np.load(OUT/f'98_all_N{ker}_image_{step}.npz')['x'][:,::4].reshape(-1,12)
            if ker!=k:
                ref=np.load(OUT/f'98_all_N{k}_1500.npz')['x'].reshape(-1,12)
                x[:,-2:]=ref[rng.integers(len(ref),size=len(x)),-2:]
            src.append(x)
    pool=np.concatenate(src);mapped,_=optical(pool)
    tr=FastChart(mapped);z,_=tr.chart.transform(mapped);pr=FixedProposal(*mixture(z,seed))
    gp=GP('98_all');m=gp.m;t=gp.target;tic=perf_counter()
    def lp(x):
        if not np.isfinite(x).all() or np.any(x[-2:]<BOUNDS[:,0]) or np.any(x[-2:]>BOUNDS[:,1]):return -np.inf
        try:
            v,p,l=t.decode(x[:-2]);return gp.logs(m.grid(v,p[8]),p[9],*np.exp(x[-2:]),k).sum()+l+imaging_logratio(p)
        except (ValueError,OverflowError,FloatingPointError):return -np.inf
    def q(x):
        v,j=optical(x);z,jj=tr.chart.transform(v)
        return pr.logpdf(z)+j+jj
    cur=pool[np.argsort(pool[:,-4])[(np.array([.05,.4,.6,.95])*len(pool)).astype(int)]].copy()
    score=np.array([lp(x) for x in cur]);hist=[];acc=np.zeros(3)
    for step in range(1,20001):
        move=step%3
        if move==0:
            zs=pr.sample(4,rng);v,j0=tr.inverse(zs);prop,j1=optical(v,True)
            ratio=q(cur)-pr.logpdf(zs)-j0-j1
        elif move==1:
            prop=cur.copy();ratio=np.zeros(4)
            for i,x in enumerate(cur):
                try:
                    c,j=chart_ridge(x);c[2]+=rng.normal(scale=rng.choice([.018,.035,.065]))
                    prop[i],jj=chart_ridge(c,True);ratio[i]=j-jj
                except ValueError:ratio[i]=-np.inf
        else:
            delta=pool[rng.integers(len(pool),size=4)]-pool[rng.integers(len(pool),size=4)]
            prop=cur+rng.choice([.18,.35,.6],size=(4,1))*delta;ratio=np.zeros(4)
        s=np.array([lp(x) if np.isfinite(rr) else -np.inf for x,rr in zip(prop,ratio)])
        take=np.zeros(4,dtype=bool);valid=np.isfinite(s)&np.isfinite(ratio)
        logu=np.log(rng.random(4));take[valid]=logu[valid]<s[valid]-score[valid]+ratio[valid]
        cur[take]=prop[take];score[take]=s[take];acc[move]+=sum(take)
        if step>300:hist.append(cur.copy())
        if step not in (1800,3600,7200,12000,20000):continue
        x=np.stack(hist,axis=1);p=np.array([np.r_[t.decode(row[:-2])[1],np.exp(row[-2:])] for row in x.reshape(-1,12)]).reshape(4,-1,12)
        R,E=diagnostics(np.concatenate([x,p],axis=2));n=300000+step
        info=dict(tag='98_all',label=label,kernel=k,steps=n,sweeps=step,seed=seed,seconds=perf_counter()-tic,
           names=NAMES+['amp_ppm','scale_min'],max_rhat=max(R),min_ess=min(E),rho_ess=E[12],passed=bool(max(R)<=1.01 and min(E)>=400),
           acceptance=(acc/(4*step/3)).tolist(),chart='independent optical, chord/intensity ridge and native differential moves',
           quantiles=np.quantile(p,[.025,.16,.5,.84,.975],axis=(0,1)).T.tolist())
        np.savez_compressed(OUT/f'{label}_{n}.npz',x=x,physical=p);jsonout(f'{label}_{n}.json',info)
        print(label,n,round(max(R),4),int(min(E)),flush=True)
        if info['passed']:return
if __name__=='__main__':run(int(sys.argv[1]))

