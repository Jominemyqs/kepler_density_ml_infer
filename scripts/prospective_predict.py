"""Block Gaussian prediction of raw flux with separate, uncertain event baselines and depths."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import chi2
from population_data import EXPOSURE


def bin_sum(events, weights, n):
    return np.bincount(events, weights=weights, minlength=n)


def baseline_update(X, residual, sigma, ids, n):
    """Posterior mean and covariance in prior-standardized polynomial coefficients."""
    d = X.shape[1]
    w = sigma**-2
    gram = np.broadcast_to(np.eye(d), (n,d,d)).copy()
    rhs = np.zeros((n,d))
    for i in range(d):
        rhs[:,i] = bin_sum(ids, X[:,i]*residual*w,n)
        for j in range(i+1):
            term = bin_sum(ids,X[:,i]*X[:,j]*w,n)
            gram[:,i,j] += term
            if i != j:
                gram[:,j,i] += term
    cov = np.linalg.inv(gram)
    return (cov @ rhs[...,None])[...,0], cov


def gaussian_stats(r, sigma, X, event, n):
    """Independent-event Woodbury solve, with X including all random-effect scales."""
    m,V = baseline_update(X,r,sigma,event,n)
    w = sigma**-2
    inv_r = (r-(X*m[event]).sum(1))*w
    q = bin_sum(event,r*inv_r,n)
    logdet = bin_sum(event,np.log(2*np.pi*sigma**2),n)-np.linalg.slogdet(V)[1]
    return q, -.5*(q+logdet), inv_r, V


class Prediction:
    def __init__(self,target):
        self.target = target
        w = target.win
        d = w.data
        planet = target.host.planets[0]
        duration = planet['NEA_DURATION_HR']/24
        half_exp = EXPOSURE[planet['cadence']]/172800
        dt = abs(d['DT'])
        self.oot = dt-half_exp >= .75*duration
        inner = dt+half_exp <= .5*duration
        left = np.bincount(w.event[self.oot & (d['DT']<0)],minlength=w.n)
        right = np.bincount(w.event[self.oot & (d['DT']>0)],minlength=w.n)
        self.covered = (left>0)&(right>0)
        self.inner = inner & self.covered[w.event]
        self.base_design = .05*w.u[:,None]**np.arange(4)*w.active[w.event]
        # OOT updating assumes a flat continuum. The actual flux model is checked per draw.
        self.beta,self.cov = baseline_update(self.base_design[self.oot], w.y[self.oot],
            d['FLUX_ERR'][self.oot],w.event[self.oot],w.n)

    def fields(self,x):
        w=self.target.win
        v,p,_=self.target.decode(x)
        g=w.grid(v[0],p[3])
        delta=np.interp(w.data['DT'],w.t,g)
        return delta, (1+delta[:,None])*self.base_design, p[-1]

    def inner_scores(self,x):
        w=self.target.win
        f,B,sd=self.fields(x)
        flat=not np.any(abs(f[self.oot])>1e-10)
        mask=self.inner
        e=w.event[mask];b=w.data['bin'][mask];s=w.data['FLUX_ERR'][mask]
        occupied,b=np.unique(b,return_inverse=True)
        nb=len(occupied)
        if not nb:return {},flat
        wg=s**-2
        den=bin_sum(b,wg,nb)
        results={}
        for task in ['unconditional','conditional']:
            C=(self.cov if task=='conditional' else
               np.broadcast_to(np.eye(4),(w.n,4,4)))
            base=B[mask]
            r=w.y[mask]-f[mask]
            if task=='conditional':
                r=r-(base*self.beta[e]).sum(1)
            Xb=np.einsum('ni,nij->nj',base,np.linalg.cholesky(C)[e])
            X=np.column_stack([Xb,sd*f[mask]])
            q,ll,inv_r,V=gaussian_stats(r,s,X,e,w.n)
            # Rank-one transit signal in the precision metric of the full predictive covariance.
            f0=f[mask]
            v=np.stack([bin_sum(e,wg*f0*col,w.n) for col in X.T],axis=1)
            G=bin_sum(e,wg*f0*f0,w.n)-np.einsum('ei,eij,ej->e',v,V,v)
            rank=G>1e-12
            z=bin_sum(e,f0*inv_r,w.n)
            D=np.sum(z[rank]**2/G[rank])
            rbar=bin_sum(b,wg*r,nb)/den
            U=np.stack([bin_sum(e*nb+b,wg*col/den[b],w.n*nb).reshape(w.n,nb) for col in X.T],axis=2)
            K=np.diag(1/den)+np.einsum('ebi,eci->bc',U,U)
            L=cho_factor(K,lower=True);Q=rbar@cho_solve(L,rbar)
            results[task]=dict(raw_tail=chi2.sf(q.sum(),len(e)),fold_tail=chi2.sf(Q,nb),
                depth_tail=chi2.sf(D,rank.sum()) if rank.any() else np.nan,
                observable_depths=int(rank.sum()),inner_loglike=ll.sum(),
                event_ll=ll[np.unique(e)],raw_points=len(e),events=len(np.unique(e)),bins=nb,
                fold_sd_ppm=1e6*np.median(np.sqrt(np.diag(K))))
        return results,flat

    def fit_sensitivity(self,x):
        """Log ratios relative to the fitted density; no predictive-block measurements."""
        w=self.target.win;d=w.data
        f,B,sd=self.fields(x);s=d['FLUX_ERR']
        X=np.column_stack([B,sd*f])
        r=w.y-f
        ll=gaussian_stats(r,s,X,w.event,w.n)[1].sum()
        inflated=gaussian_stats(r,1.10*s,X,w.event,w.n)[1].sum()-ll
        # Keep the OOT likelihood and all other fit points. Change only the updated
        # baseline covariance for new predictions within each *fitting* event.
        rest=~self.oot
        e=w.event[rest]
        residual=r[rest]-(B[rest]*self.beta[e]).sum(1)
        depth=sd*f[rest,None]
        chol=np.linalg.cholesky(self.cov)
        baseline=np.einsum('ni,nij->nj',B[rest],chol[e])
        fixed=gaussian_stats(residual,s[rest],depth,e,w.n)[1]
        propagated=gaussian_stats(residual,s[rest],np.column_stack([baseline,depth]),e,w.n)[1]
        return inflated,(fixed-propagated).sum(),not np.any(abs(f[self.oot])>1e-10)

