"""Secondary held-out test: condition only each new event's Gaussian effects on its OOT flux."""
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor,cho_solve
from scipy.stats import chi2
from stageb_sampler import OUT
from stageb_windows import EventTarget
from stageb_assess import take,pred_score

def score(m,x):
    w=m.win;d=w.data;sd=np.exp(x[-1]);v,p,_=m.decode(x)
    g=w.grid(v[0],p[3]);F=1+np.interp(d['DT'],w.t,g);N=w.n
    U=np.c_[.05*F[:,None]*w.u[:,None]**np.arange(4)*w.active[w.event],sd*(F-1)]
    oot=abs(d['DT'])>.75*m.host.planets[0]['NEA_DURATION_HR']/24
    target=~oot;e=w.event;b=d['bin'];B=m.fold.nb
    G=np.tile(np.eye(5),(N,1,1));rhs=np.zeros((N,5));sel=e[oot]
    D=d['FLUX_ERR'][oot]**-2;UR=U[oot]
    for j in range(5):
        rhs[:,j]=np.bincount(sel,weights=D*UR[:,j]*(d['FLUX'][oot]-F[oot]),minlength=N)
        for k in range(j+1):
            extra=np.bincount(sel,weights=D*UR[:,j]*UR[:,k],minlength=N)
            G[:,j,k]+=extra
            if j!=k:G[:,k,j]+=extra
    cov=np.linalg.inv(G);a=(cov@rhs[:,:,None])[:,:,0]
    e=e[target];b=b[target];den=np.bincount(b,weights=d['FLUX_DET_ERR'][target]**-2,minlength=B);ok=den>0
    wt=d['FLUX_DET_ERR'][target]**-2/den[b]/d['TREND'][target]
    mean=np.bincount(b,weights=wt*F[target],minlength=B)[ok]
    y=np.bincount(b,weights=wt*d['FLUX'][target],minlength=B)[ok]
    A=np.stack([np.bincount(e*B+b,weights=wt*U[target,j],minlength=N*B).reshape(N,B)[:,ok] for j in range(5)],axis=-1)
    C0=np.diag(1/den[ok])
    output={}
    for label,_mu,_C in [('unconditional',mean,C0+np.einsum('ebi,eci->bc',A,A)),
            ('conditioned',mean+np.einsum('ebi,ei->b',A,a),C0+np.einsum('ebi,eij,ecj->bc',A,cov,A,optimize=True))]:
        L=cho_factor(_C,lower=True);r=y-_mu;Q=r@cho_solve(L,r);n=len(r)
        output[label]=[chi2.sf(Q,n),-.5*(Q+n*np.log(2*np.pi)+2*np.log(np.diag(L[0])).sum()),np.median(np.sqrt(_C.diagonal())),n]
    return output

def run():
    out=[]
    for k in (5780885,10264660):
        m=EventTarget(k,'full','test');x,_,_=take(OUT/'chains'/f'A_{k}_full.npz',32)
        vals=[score(m,v) for v in x]
        for label in vals[0]:
            tail,log,sd,n=np.array([d[label] for d in vals]).T
            ls,se=pred_score(log);out.append(dict(host=m.host.cfg['host'],baseline=label,bins=n[0],pp_tail=np.mean(tail),
                logscore=ls,mcse=se,median_bin_sd_ppm=np.median(sd)*1e6))
    pd.DataFrame(out).to_csv(OUT/'conditional_holdout.csv',index=False)
if __name__=='__main__':run()
