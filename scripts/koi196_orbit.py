"""Kepler-41 raw velocity and disjoint occultation timing factors."""
import hashlib
import json
import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.interpolate import RectBivariateSpline
from scipy.special import logsumexp,log_ndtr
from scipy.ndimage import median_filter
from koi1_inputs import prepare_windows
from koi1_orbit import RV,mean_anomaly
from stellar_observations import ROOT
OUT=ROOT/'results/koi196_orbit'
SRC=ROOT/'data/metadata/koi196_orbit'
CONFIG=ROOT/'results/stellar_followup'
ROW=json.loads((CONFIG/'physics_196.json').read_text())
P=ROW['NEA_PERIOD'];T0=ROW['NEA_T0_BKJD']
def prepare():
    OUT.mkdir(exist_ok=True, parents=True)
    name,sha,epochs,events,q,kic=prepare_windows(196,OUT)
    assert kic==9410930 and min(q)>2
    frame=pd.read_csv(SRC/'santerne_table3.csv')
    frame['bjd']=2454900+frame.bjd_minus2454900
    frame['dt_days']=(frame.bjd-2454833-T0+P/2)%P-P/2
    frame['use']=abs(frame.dt_days)>.065
    frame['rv']=(frame.rv_kms+27)*1000;frame['error']=frame.error_kms*1000
    frame['instrument']='SOPHIE'
    frame.to_csv(OUT/'rv_design.csv',index=False)
    design=dict(kic=kic,member=name,sha256=sha,quarter_counts=dict(zip(map(str,np.unique(q)),map(int,np.unique(q,return_counts=True)[1]))),
                n=len(events),events=len(epochs),rv_kept=int(frame.use.sum()))
    (OUT/'design.json').write_text(json.dumps(design,indent=2))

def velocity(frame=None,nodes=24):
    if frame is None:frame=pd.read_csv(OUT/'rv_design.csv')
    return RV(nodes,frame=frame,period=P)

def rv_grid():
    rv=velocity();x=np.linspace(-.65,.65,121)
    z=np.array([[rv.loglike(h,k,2454833+T0) for k in x] for h in x])
    np.savez_compressed(OUT/'rv_grid.npz',axis=x,loglike=z)

def shape(t,center,duration,fraction):
    """LC-integrated trapezoid; phase units for t and center, duration in days."""
    distance=abs((t-center)*P)
    return np.clip((duration/2-distance)/(fraction*duration),0,1)

def timing_grid(width=.28, filename="timing.npz"):
    groups=[];manifest=[]
    for q in [1,2]:
        path=SRC/f'q{q}.fits'
        sha=hashlib.sha256(path.read_bytes()).hexdigest()
        expected={1:'082edd2a40b2cd20aa17447929758f96666b831da66c14ba97b811c27b104993',
                  2:'229a195a00164d8d961435aec7140f2e38028724467a0c7d73fe27957a84d243'}
        if sha!=expected[q]:
            raise ValueError(f'Q{q} light curve differs from the audited DR25 input')
        with fits.open(path) as h:
            assert h[0].header['KEPLERID']==9410930 and h[0].header['QUARTER']==q and h[0].header['DATA_REL']==25
            header=h[1].header
            assert header['TIMESYS']=='TDB' and header['TIMEUNIT']=='d'
            assert header['BJDREFI']+header['BJDREFF']==2454833
            assert h[1].columns['SAP_FLUX'].unit==h[1].columns['SAP_FLUX_ERR'].unit=='e-/s'
            d=h[1].data
            t,y,s=[np.array(d[k],float) for k in ['TIME','SAP_FLUX','SAP_FLUX_ERR']]
            ok=(d['SAP_QUALITY']==0)&np.isfinite(t+y+s)&(s>0)
        t,y,s=t[ok],y[ok],s[ok]
        epoch=np.floor((t-T0)/P).astype(int);dt=(t-T0)/P-epoch-.5
        count=0
        for ep in np.unique(epoch):
            ix=(epoch==ep)&(abs(dt)<width)
            if ix.sum()<30 or sum(dt[ix]<0)<8 or sum(dt[ix]>0)<8:continue
            yy=y[ix];med=np.median(yy);sig=s[ix]/med
            scale=max(1,np.median(abs(np.diff(yy/med)-np.median(np.diff(yy/med))))/(.67449*np.sqrt(2)*np.median(sig)))
            residual=yy/med-median_filter(yy/med,size=5,mode='nearest')
            keep=abs(residual)<8*sig*scale
            groups.append((dt[ix][keep],(yy[keep]/med-1)*1e6,sig[keep]*scale*1e6,q,ep));count+=1
        manifest.append(dict(quarter=q,events=count,sha256=sha,
                             start=t.min(),end=t.max(),points=sum(len(g[0]) for g in groups if g[3]==q)))
    if filename=="timing.npz":
        (OUT/'occultation_inputs.json').write_text(json.dumps(manifest,indent=2))
    phase=np.linspace(-.38,.38,761)
    results={}
    for degree in (1,2):
        byquarter=np.zeros((2,9,len(phase),2));offset=(np.arange(7)-3)/7*29.4244/(1440*P)
        for t,y,s,q,_ in groups:
            B=np.polynomial.polynomial.polyvander(t,degree)/s[:,None]
            Q=np.linalg.qr(B,mode='reduced')[0];yp=y/s-Q@(Q.T@(y/s))
            # Projection of local polynomial coefficients; determinant cancels across templates.
            u=t[:,None,None]+offset[None,:,None]
            for j,(dur,frac) in enumerate((a,b) for a in [1.4,2.4,3.4] for b in [.10,.22,.34]):
                A=-shape(u,phase,dur/24,frac).mean(axis=1)/s[:,None]
                proj=Q.T@A
                byquarter[q-1,j,:,0]+=yp@A
                byquarter[q-1,j,:,1]+=(A*A).sum(0)-(proj*proj).sum(0)
        for group in ('q1','q2','both'):
            ab=byquarter.sum(0) if group=='both' else byquarter[int(group[-1])-1]
            prec=np.maximum(ab[:,:,1],0)+1/100**2
            terms=.5*ab[:,:,0]**2/prec-.5*np.log(prec*100**2)+np.log(2)+log_ndtr(ab[:,:,0]/np.sqrt(prec))
            results[f'{group}_{degree}']=logsumexp(terms,axis=0)-np.log(len(terms))
    np.savez_compressed(OUT/filename,phase=phase,**results)

def phase_shift(h,k):
    e=np.hypot(h,k);w=np.arctan2(k,h)
    delta=mean_anomaly(1.5*np.pi-w,e)-mean_anomaly(.5*np.pi-w,e)
    return (delta%(2*np.pi))/(2*np.pi)-.5+31/(86400*P)

class Factors:
    def __init__(self,orbit):
        self.orbit=orbit
        if orbit in ('O2','O4'):
            d=np.load(OUT/'timing.npz');self.phase=d['phase'];self.logtiming=d['both_2']
        if orbit in ('O3','O4'):
            d=np.load(OUT/'rv_grid.npz');self.axis=d['axis'];self.spline=RectBivariateSpline(self.axis,self.axis,d['loglike'])
            self.rv=velocity()
    def __call__(self,h,k):
        v=0.
        if self.orbit in ('O2','O4'):v+=np.interp(phase_shift(h,k),self.phase,self.logtiming,left=0,right=0)
        if self.orbit in ('O3','O4'):
            v+=self.spline.ev(h,k).item() if max(abs(h),abs(k))<=self.axis[-1] else self.rv.loglike(h,k,2454833+T0)
        return v
if __name__=='__main__':
    prepare();rv_grid();timing_grid()

