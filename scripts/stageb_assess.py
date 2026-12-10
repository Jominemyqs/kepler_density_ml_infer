"""Predictive scores compared on common data spaces, with equal draws from every chain."""
import json
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import chi2
from stageb_sampler import OUT,PILOT
from stageb_windows import EventTarget,release
from population_data import EXPOSURE
from population_model import HostModel

def integration(lw,rho):
    w=np.exp(lw-logsumexp(lw));idx=np.argsort(rho);v=rho[idx];q=np.interp(.5,np.cumsum(w[idx])-w[idx]/2,v)
    half=np.diff(np.quantile(rho,[.16,.84]))[0]/2
    return 1/(len(w)*(w@w)),(q-np.median(rho))/half

def pred_score(arr):
    arr=np.array(arr).reshape(4,-1)
    means=logsumexp(arr,axis=1)-np.log(arr.shape[1])
    return float(logsumexp(means)-np.log(4)),float(np.std(means,ddof=1)/2)

def take(path,n=96):
    with np.load(path) as f:
        x=f['x'];p=f['physical'];j=np.linspace(0,x.shape[1]-1,n,dtype=int)
        return x[:,j].reshape(-1,x.shape[-1]),p[:,j].reshape(-1,p.shape[-1]),p

def full_check(m,x):
    v,p,_=m.decode(x);win=m.win;sd=p[-1];g=win.grid(v[0],p[3])
    base,a,G=win.terms(g);den=1+sd**2*G
    ll=win.likelihood((base,a,G),sd)
    sums=win.base.copy()
    win.update(len(win.event),win.event,win.index,win.alpha,win.u,win.w,win.y,g,sums)
    gram=np.eye(4)+.05**2*sums[:,win.product]*win.active[:,:,None]*win.active[:,None,:]
    Q=-2*ll-np.log(den)-np.linalg.slogdet(gram)[1]
    depthq=(a*a/(G*den)).sum()
    return ll.sum()-.5*win.norm.sum(),chi2.sf(Q.sum(),len(win.y)),chi2.sf(depthq,win.n)

def compression():
    rows=[];joint=[];bridge=[]
    for k in (5780885,10264660):
        pilot=HostModel(k,'source','test');host=pilot.cfg['host']
        methods=['fold','full']
        if (OUT/'chains'/f'A_{k}_ensemble.json').exists():methods.insert(1,'ensemble')
        for method in methods:
            rep='fold' if method=='ensemble' else method
            tag=f'A_{k}_{method}'
            info=json.loads((OUT/'chains'/f'{tag}.json').read_text())
            x,p,allp=take(OUT/'chains'/f'{tag}.npz')
            a=EventTarget(k,rep);f=EventTarget(k,rep,fine=True);t=EventTarget(k,rep,side='test')
            lw=np.array([f.logp(v)-a.logp(v) for v in x]);ess,shift=integration(lw,p[:,0])
            fold=np.array([t.values(v,'fold') for v in x])
            full=np.array([full_check(t,v) for v in x])
            F,Fse=pred_score(fold[:,0]);U,Use=pred_score(full[:,0])
            pilotq=np.array([sum(pilot.residual(v[:-1])[0]**2) for v in x])
            dtail=full[:,2].mean()
            row=dict(host=host,rep=method,**{j:info[j] for j in ['passed','rhat','ess','seconds']},
                fit_points=len(a.win.y),test_points=len(t.win.y),fit_events=a.win.n,test_events=t.win.n,
                ess_fraction=ess,median_shift_halfwidth=shift,fold_score=F,fold_score_mcse=Fse,
                full_score=U,full_score_mcse=Use,fold_tail=chi2.sf(fold[:,1],fold[:,2]).mean(),
                full_tail=full[:,1].mean(),event_depth_tail=dtail,pilot_cov_tail_same_draws=chi2.sf(pilotq,pilot.nobs).mean())
            for col,j in [('rho',0),('q1',1),('q2',2),('b',4),('r',5),('h',6),('k',7),('sd',9)]:
                vs=allp[:,:,j].ravel()
                for lab,v in zip(['025','16','50','84','975'],np.quantile(vs,[.025,.16,.5,.84,.975])):row[col+lab]=v
            rows.append(row)
            cols=[0,1,2,4,5,6,7,8,9]
            names=['rho','q1','q2','b','r','h','k','epoch','sd']
            c=np.corrcoef(allp[:,:,cols].reshape(-1,len(cols)).T)
            for i in range(len(cols)):
                for j in range(i):joint.append(dict(host=host,rep=method,left=names[i],right=names[j],r=c[i,j]))
        # Reevaluate original fit draws under the matched covariance and forward projection.
        with np.load(PILOT/'refined'/f'{k}_source.npz') as d:
            xs=d['x'][:,::160].reshape(-1,pilot.dim)
        t=EventTarget(k,'fold','test');sref=np.median(allp[:,:,9])
        new=[];old=[];base=[];covdiag=[]
        _,_,y,inv=pilot.parts[0];oldC=np.linalg.inv(inv)@np.linalg.inv(inv).T
        for v in xs:
            u,physical,_=t.host.decode(v)
            g=t.win.grid(u[0],physical[3])
            mu,C=t.fold.moments(g,sref)
            r=y-mu
            new.append(chi2.sf(r@np.linalg.solve(C,r),len(y)))
            base.append(chi2.sf(sum((inv@r)**2),len(y)))
            old.append(chi2.sf(sum(pilot.residual(v)[0]**2),len(y)))
            covdiag.append(np.median(np.sqrt(C.diagonal()/oldC.diagonal())))
        bridge.append(dict(host=host,pilot_tail=np.mean(old),matched_mean_old_cov_tail=np.mean(base),
            matched_mean_new_cov_tail=np.mean(new),sd_fixed=sref,median_bin_sd_ratio=np.median(covdiag)))
    for name,data in [('compression',rows),('compression_correlations',joint),('covariance_bridge',bridge)]:
        pd.DataFrame(data).to_csv(OUT/(name+'.csv'),index=False)

def multi():
    rows=[];masks=[]
    with release() as h:
        for k in (11086270,12252424):
            model=HostModel(k,'source');fine=HostModel(k,'source',fine=True);test=HostModel(k,'source','test')
            x,p,allp=take(OUT/'chains'/f'multi_{k}.npz',200)
            info=json.loads((OUT/'chains'/f'multi_{k}.json').read_text())
            w=np.array([fine.logp(v)-model.logp(v) for v in x]);ef,sh=integration(w,p[:,0])
            R=np.stack([test.residual(v)[0] for v in x]);off=0
            for j,(planet,part) in enumerate(zip(model.planets,test.parts)):
                partner=model.planets[1-j];d=h[planet['tag']].data
                t=d['TIME']; ep=d['EPOCH'];dt=d['DT']
                companion_dt=(t-partner['NEA_T0_BKJD']+.5*partner['NEA_PERIOD'])%partner['NEA_PERIOD']-.5*partner['NEA_PERIOD']
                other=h[partner['tag']].data
                dup=np.intersect1d(t[(d['FLAG']==0)&(abs(dt)<planet['window'])],other['TIME'][(other['FLAG']==0)&(abs(other['DT'])<partner['window'])])
                n=len(part[2]);r=R[:,off:off+n];off+=n
                with np.load(PILOT/'observations'/(planet['koi']+'.npz')) as des:
                    use=(d['FLAG']==0)&(abs(dt)<planet['window'])&~np.isin(t,dup)&np.isin(ep,des['epoch'][np.isin(des['split'],[1,2])])
                    danger=abs(companion_dt)<.5*(partner['NEA_DURATION_HR']/24+EXPOSURE[planet['cadence']]/86400)
                    masks.append(dict(kic=k,koi=planet['koi'],shared_exposures=len(dup),flag4=int(((d['FLAG']&4)!=0).sum()),
                        retained_companion_overlap=int((use&danger).sum()),fit_test_points=int(use.sum()),source=planet['source'],
                        k_scale=planet['ECC_PRIOR_PARAM']))
                b=allp[:,:,4+5*j];rr=allp[:,:,5+5*j]
                rows.append(dict(kic=k,koi=planet['koi'],rhat=info['rhat'],ess=info['ess'],passed=info['passed'],ef=ef,shift=sh,
                    held_tail=chi2.sf((r*r).sum(1),n).mean(),joint_tail=chi2.sf((R*R).sum(1),R.shape[1]).mean(),
                    grazing_probability=(b+rr>1).mean(),chain_grazing=json.dumps((b+rr>1).mean(1).tolist()),
                    chain_density_medians=json.dumps(info['chain_rho']),rho16=np.quantile(allp[:,:,0],.16),rho50=np.median(allp[:,:,0]),rho84=np.quantile(allp[:,:,0],.84)))
    pd.DataFrame(rows).to_csv(OUT/'multi.csv',index=False);pd.DataFrame(masks).to_csv(OUT/'multi_masks.csv',index=False)
if __name__=='__main__':
    import sys
    {'A':compression,'B':multi}[sys.argv[1]]()
