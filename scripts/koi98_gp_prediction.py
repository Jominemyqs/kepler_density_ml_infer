"""Marginal block scores and matched residual operators on new event replicates."""
import ctypes
import json
import numpy as np
from numpy.ctypeslib import ndpointer
from scipy.stats import chi2
from koi98_gp import OUT,GP,Target,jsonout
from koi98_window_validate import samples,logmean,whitened_residual_stats,diagnostic
from koi98_window import OUT as WHITE

def chain(label):
    options=[]
    for f in OUT.glob(label+'_*.json'):
        if not f.stem[len(label)+1:].isdigit():continue
        info=json.loads(f.read_text());options.append((info['passed'],info['steps'],f))
    path=max(options)[2]
    return json.loads(path.read_text()),dict(np.load(path.with_suffix('.npz')))

def draw(gp,amp,tau,kernel,rng):
    fun=ctypes.CDLL(str(OUT/'gp_draw.so')).gp_draw
    d=ndpointer(dtype=np.float64,flags='C_CONTIGUOUS');i=ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    fun.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_double,ctypes.c_double,i,d,d,d];fun.restype=None
    n=len(gp.event);out=np.empty(n)
    fun(n,kernel,amp*1e-6,tau,gp.event,gp.gap,rng.normal(size=(n,2)),out)
    return out

def prediction(block,kernel,reps=160):
    tag=f'98_omit{block}';info,c=chain(f'{tag}_N{kernel}');rng=np.random.default_rng(98475+31*block+kernel)
    t=Target(tag);m=t.model;sel=~t.mask[m.event];gp=GP(tag,sel,t)
    dt=m.data['DT'][sel];sigma=gp.args[2];flux=gp.args[4];weight=sigma**-2
    dur=m.fit.row['NEA_DURATION_HR']/24;edges=np.linspace(-m.data['width'],m.data['width'],85)
    bin_id=np.clip(np.searchsorted(edges,dt,side='right')-1,0,83)
    denom=np.bincount(bin_id,weights=weight,minlength=84)
    events=[]
    for j in gp.events:
        k=np.flatnonzero(gp.event==j);oot=np.abs(dt[k])>.75*dur
        adj=oot[:-1]&oot[1:]&(np.diff(dt[k])*86400<1.5*58.8488)
        b=np.polynomial.polynomial.polyvander(gp.args[3][k],m.data['order'][j])
        events.append((k,oot,adj,b))
    logs=[];depth=[];stat=[];folds=[];repfolds=[]
    for ch in c['x']:
        eventlogs=[]
        for j,x in enumerate(ch[rng.choice(len(ch),min(320,len(ch)),replace=False)]):
            v,p,_=t.decode(x[:-2]);amp,tau=np.exp(x[-2:]);grid=m.grid(v,p[8])
            terms=gp.terms(grid,amp,tau,kernel)
            eventlogs.append((m.likelihood(terms,p[9])-.5*np.bincount(gp.event,minlength=m.n)*np.log(2*np.pi))[gp.events])
            a=terms[1][gp.events];g=terms[2][gp.events]
            depth.append(chi2.sf(np.sum(a*a/(g*(1+p[9]**2*g))),len(g)))
            if j>=reps//4:continue
            # Generate fluxes before evaluating any observed held-out diagnostic.
            red=draw(gp,amp,tau,kernel,rng);white=rng.normal(size=len(red))
            f=np.interp(dt,m.t,grid);fo=np.zeros(84);fr=np.zeros(84);statistics=np.zeros((2,6))
            for k,oot,adj,B in events:
                s=sigma[k]
                A=np.column_stack([.05*B*(1+f[k,None]),p[9]*f[k]])/s[:,None]
                z=(flux[k]-f[k])/s
                rep=A@rng.normal(size=A.shape[1])+red[k]/s+white[k]
                ao=A[oot];inv=np.linalg.inv(np.eye(A.shape[1])+ao.T@ao)
                for which,(vec,fold) in enumerate(((z,fo),(rep,fr))):
                    statistics[which]+=whitened_residual_stats(vec,A,oot,adj)
                    resid=(vec-A@(inv@(ao.T@vec[oot])))*s
                    fold+=np.bincount(bin_id[k],weights=resid*weight[k],minlength=84)
            stat.append([*diagnostic(statistics[0]),*diagnostic(statistics[1])])
            folds.append(1e6*fo/denom);repfolds.append(1e6*fr/denom)
        logs.append(eventlogs)
    logs=np.array(logs);stat=np.array(stat);folds=np.array(folds);repfolds=np.array(repfolds)
    joint=logs.sum(-1);perchain=logmean(joint,1)
    old=json.loads((WHITE/f'predictions_{tag}.json').read_text())
    qr=lambda a:np.quantile(a,[.025,.5,.975]).tolist()
    rr=np.sqrt((repfolds**2).mean(1));score=float(logmean(joint.ravel()))
    result=dict(tag=tag,kernel=kernel,chain_seed=info['seed'],chain_steps=info['steps'],joint_log_score=score,
        delta_N0=score-old['joint_log_score'],chain_score_spread=np.ptp(perchain),
        sum_event_log_scores=logmean(logs.reshape(-1,len(gp.events))).sum(),
        score_weight_ess=float(np.exp(2*np.logaddexp.reduce(joint.ravel())-np.logaddexp.reduce(2*joint.ravel()))),
        depth_p=np.mean(depth),oot_sd_obs=np.median(stat[:,0]),oot_sd_rep=qr(stat[:,2]),
        lag1_obs=np.median(stat[:,1]),lag1_rep=qr(stat[:,3]),fold_rms_obs=np.sqrt(np.mean(folds.mean(0)**2)),
        fold_rms_rep=qr(rr),fold_tail=np.mean(rr>=np.sqrt(np.mean(folds**2,axis=1))))
    jsonout(f'predict_{tag}_N{kernel}.json',result)
    np.savez_compressed(OUT/f'predict_{tag}_N{kernel}.npz',loglik=logs,epochs=m.data['epoch'][gp.events],
        edges=edges,obs=folds,rep=repfolds,stat=stat)
if __name__=='__main__':
    import sys
    prediction(*map(int,sys.argv[1:]))

