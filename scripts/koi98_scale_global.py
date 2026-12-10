"""Search the OOT likelihood outside the local mode, including subcadence scales."""
import sys,json
import numpy as np
from scipy.special import logsumexp
from koi98_scale import OUT,GP,Target,normalized,quantiles

def cells(*segments):
    edges=np.unique(np.concatenate(segments))
    return np.exp((edges[:-1]+edges[1:])/2),np.diff(edges)

def axis(lo,hi,n):return np.linspace(np.log(lo),np.log(hi),n+1)

def run(k):
    t=Target('98_all');m=t.model
    mask=np.abs(m.data['DT'])>.75*m.fit.row['NEA_DURATION_HR']/24
    gp=GP(t.tag,mask,t);grid=np.zeros(len(m.t));n=len(gp.event)
    R,dr=cells(axis(.25/1.3,350/.6,42),axis(40,75,35))
    T,dt=cells(axis(.05,.5,20),axis(.5,30,35),axis(30,120,12),axis(6,19,35))
    S,ds=cells(axis(.6,.75,10),axis(.75,1.25,38),axis(1.25,1.3,6),axis(.975,1.008,37))
    val=np.empty((len(R),len(T),len(S)))
    B=.05*m.active
    for j,r in enumerate(R):
        for i,tau in enumerate(T):
            g,ld=gp.moments(grid,r,tau,k)
            M=g[:,1:5,1:5]*B[:,None,:]*B[:,:,None];rhs=B*g[:,1:5,0]
            eig,V=np.linalg.eigh(M);eig=eig.clip(0)
            sq=np.einsum('nji,nj->ni',V,rhs)**2
            denom=eig[...,None]+S**2
            q=(g[:,0,0].sum()-(sq[...,None]/denom).sum((0,1)))/S**2
            val[j,i]=-.5*(ld.sum()+2*n*np.log(S)+np.log1p(eig[...,None]/S**2).sum((0,1))+q)
    logmass=val+np.log(dr)[:,None,None]+np.log(dt)[None,:,None]+np.log(ds)
    rr,tt,ss=np.meshgrid(R,T,S,indexing='ij');aa=rr*ss
    ok=(aa>.25)&(aa<350)
    old=(aa>1)&(aa<250)&(tt>.5)&(tt<30)&(ss>.75)&(ss<1.25)
    prob=normalized(logmass[ok]);qs=[quantiles(a[ok],prob).tolist() for a in [ss,aa,tt]]
    areas={name:float((logsumexp(logmass[ok&sel])-logsumexp(logmass[ok]))/np.log(10))
           for name,sel in [('tau_below_half_min',tt<.5),('tau_above_30',tt>30),('outside_original',~old)]}
    lo=(tt<.5)&ok
    info=dict(quantiles=qs,log10_mass=areas,best_subcadence_loglike_loss=float(val[ok].max()-val[lo].max()))
    np.savez_compressed(OUT/f'oot_grid_N{k}.npz',ratio=R,tau=T,scale=S,logcellmass=logmass,valid=ok)
    (OUT/f'oot_grid_N{k}.json').write_text(json.dumps(info,indent=2))
if __name__=='__main__':run(int(sys.argv[1]))

