"""External RV and eclipse factors on the planetary h,k plane."""
import json
import numpy as np
import pandas as pd
from scipy.interpolate import RectBivariateSpline
from scipy.special import logsumexp,log_ndtr
from koi1_inputs import OUT,P,T0

def mean_anomaly(f,e):
    E=2*np.arctan2(np.sqrt(1-e)*np.sin(f/2),np.sqrt(1+e)*np.cos(f/2))
    return E-e*np.sin(E)

def rv_shape(times,h,k,t0=T0,period=P):
    e=np.hypot(h,k);w=np.arctan2(k,h)
    M=(mean_anomaly(np.pi/2-w,e)+2*np.pi*(times-t0)/period+np.pi)%(2*np.pi)-np.pi
    E=M.copy()
    for _ in range(12):
        diff=(E-e*np.sin(E)-M)/(1-e*np.cos(E)); E-=diff
        if np.max(abs(diff))<1e-12:break
    f=2*np.arctan2(np.sqrt(1+e)*np.sin(E/2),np.sqrt(1-e)*np.cos(E/2))
    return np.cos(w+f)+h

def eclipse(h,k):
    # Events separated by 148.5 and 45.5 periods from the Holman epoch.
    # Propagate shared ephemeris uncertainties with unknown cov(T,P) set to zero.
    e=np.hypot(h,k);w=np.arctan2(k,h)
    primary=mean_anomaly(np.pi/2-w,e)
    secondary=mean_anomaly(3*np.pi/2-w,e)
    phase=(secondary-primary)%(2*np.pi)/(2*np.pi)-.5
    predict=phase*P*1440+37/60
    residual=np.stack([predict-1.8,predict-.7],axis=-1)
    return -.5*np.einsum('...i,ij,...j->...',residual,ECL_INV,residual)
_cycles=np.array([148.5,45.5])
ECL_INV=np.linalg.inv(np.diag(np.array([3.6,3.1])**2)+(.00038*1440)**2+
                        np.outer(_cycles,_cycles)*(.000017*1440)**2)

class RV:
    """Integrate positive K, a common drift and offsets/jitters for one or two instruments."""
    def __init__(self,nodes=16,instrument=None,frame=None,period=P):
        frame=pd.read_csv(OUT/'rv_design.csv') if frame is None else frame
        self.period=period;self.groups=[]
        x,w=np.polynomial.legendre.leggauss(nodes)
        self.logw=np.log(w/2)
        for name,g in frame[frame.use].groupby('instrument'):
            if instrument is not None and name!=instrument:continue
            jitter=np.exp(np.log(.3)+(x+1)/2*np.log(60/.3))
            inv=1/(g.error.to_numpy()**2+jitter[:,None]**2)
            A=inv.sum(1)+1e-6
            # Marginalize offset N(0,1000²); then K and shared trend.
            d=(g.bjd.to_numpy()-2455000)/365.25;y=g.rv.to_numpy()
            def dot(u,v):
                return inv@(u*v)-(inv@u)*(inv@v)/A
            norm=np.log(inv).sum(1)-np.log(A*1e6)-dot(y,y)
            self.groups.append((g.bjd.to_numpy(),d,y,inv,A,norm,dot(d,d),dot(d,y)))
    def loglike(self,h,k,t0=T0):
        parts=[]
        for t,d,y,inv,A,norm,dd,dy in self.groups:
            f=rv_shape(t,h,k,t0,self.period);v=inv@f
            ff=inv@(f*f)-v*v/A
            fd=inv@(f*d)-v*(inv@d)/A
            fy=inv@(f*y)-v*(inv@y)/A
            parts.append([norm,ff,fd,dd,fy,dy])
        if len(parts)==1:
            c,F,G,D,U,V=parts[0]; quadrature=self.logw
        else:
            c,F,G,D,U,V=[a[:,None]+b[None,:] for a,b in zip(*parts)]
            quadrature=self.logw[:,None]+self.logw[None,:]
        # D aliases a cached moment when fitting a single instrument.
        F=F+1/250**2;D=D+1/50**2
        det=F*D-G*G
        mu=(D*U-G*V)/det
        l=.5*(c+(D*U**2-2*G*U*V+F*V**2)/det-np.log(det))+log_ndtr(mu/np.sqrt(D/det))
        return logsumexp(l+quadrature)

class RVGrid:
    def __init__(self):
        d=np.load(OUT/'rv_grid.npz');self.x=d['axis']
        self.spline=RectBivariateSpline(self.x,self.x,d['loglike']);self.rv=RV()
    def __call__(self,h,k):
        if max(abs(h),abs(k))>self.x[-1]:return self.rv.loglike(h,k)
        return self.spline.ev(h,k).item()

def make_grid():
    r=RV();x=np.linspace(-.24,.24,97)
    z=np.array([[r.loglike(h,k) for k in x] for h in x])
    np.savez_compressed(OUT/'rv_grid.npz',axis=x,loglike=z)
    interp=RVGrid();rng=np.random.default_rng(37523);pts=rng.uniform(-.19,.19,(80,2))
    fine=RV(32)
    errs=[[interp(h,k)-r.loglike(h,k),r.loglike(h,k)-fine.loglike(h,k)] for h,k in pts]
    near=pts[(pts**2).sum(1)<.08**2]
    diffs=[r.loglike(h,k,T0+120/86400)-r.loglike(h,k) for h,k in near]
    (OUT/'rv_numerics.json').write_text(json.dumps(dict(max_grid_error=np.max(np.abs(errs),axis=0).tolist(),
             clock_plus120s_loglike_change_range=[min(diffs),max(diffs)]),indent=2))
if __name__=='__main__':make_grid()

