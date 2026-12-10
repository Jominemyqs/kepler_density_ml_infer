"""Independent APOGEE visit likelihood, with analytic positive-amplitude marginalization."""
import json
from functools import partial
from unittest.mock import patch
import numpy as np
import pandas as pd
from astropy.coordinates import EarthLocation,SkyCoord
from astropy.time import Time
from astropy.utils import iers
import astropy.units as u
from scipy.special import log_ndtr,logsumexp
from scipy.stats import truncnorm
from koi1_orbit import rv_shape
from koi850_evidence import OUT as META
from koi850_fit import OUT,SOURCE,PhysicalTarget
import hier_events
import hier_predict

cfg=json.loads((SOURCE/'config/6291653.json').read_text())['planets'][0]
PERIOD=cfg['NEA_PERIOD']
T0=2454833+cfg['NEA_T0_BKJD']

def tsv(path):
    from io import StringIO
    rows=[s for s in path.read_text().splitlines() if s and not s.startswith('#')]
    return pd.read_csv(StringIO('\n'.join(rows[:1]+rows[3:])),sep='\t',skipinitialspace=True)

def visits():
    d=tsv(META/'apogee_allvis.tsv')
    assert d.Visit.is_unique and d.APOGEE.str.strip().eq('2M19353074+4139423').all()
    d['use']=d.VHelio.notna() & d.e_RV.gt(0)
    for key,bits in [('SFlag',[0,3,4,18,19,22]),('FlRV',[4,5,6,8,9,10])]:
        d['use'] &= (d[key].astype(int)&sum(1<<b for b in bits))==0
    iers.conf.auto_download=False
    t=Time(d.JD.to_numpy(),format='jd',scale='utc',location=EarthLocation.from_geodetic(-105.82,32.78,2788))
    d['bjd']=(t.tdb+t.light_travel_time(SkyCoord(293.87810462,41.66172348,unit=u.deg))).jd
    d['phase']=(d.bjd-T0)%PERIOD/PERIOD
    return d[['Visit','Plate','JD','bjd','phase','VHelio','e_RV','SNR','SFlag','FlRV','Ncomp','use']]

class Velocity:
    def __init__(self,d,plate=False,scale=.5,nodes=32):
        self.t=d.bjd.to_numpy();self.scale=scale
        nodes,w=np.polynomial.legendre.leggauss(nodes)
        self.jitter=.01*50**((1+nodes)/2)
        self.inv=1/(self.jitter[:,None]**2+d.e_RV.to_numpy()**2)
        y=d.VHelio.to_numpy()
        self.base=np.log(w/2)+.5*np.log(self.inv).sum(1)
        self.groups=[]
        for mask in ([d.Plate==v for v in d.Plate.unique()] if plate else [np.ones(len(y),bool)]):
            inv=self.inv[:,mask];sw=inv.sum(1)
            yc=y[mask]-(inv@y[mask]/sw)[:,None]
            self.base-=.5*(np.log(sw)+(inv*yc**2).sum(1))
            self.groups.append((mask,inv,sw,inv*yc))

    def moments(self,f):
        A=np.full(len(self.base),1/self.scale**2);B=np.zeros_like(A)
        for mask,inv,sw,iy in self.groups:
            z=f[mask]
            A+=inv@(z*z)-(inv@z)**2/sw
            B+=iy@z
        sd=1/np.sqrt(A);z=B*sd
        lw=self.base+.5*z*z+np.log(sd/self.scale)+log_ndtr(z)+np.log(2)
        return lw,B/A,sd

    def terms(self,h,k,dt=0):
        return self.moments(rv_shape(self.t,h,k,T0+dt/86400,PERIOD))

def norm(logw):
    return np.exp(logw-logsumexp(logw))

def run():
    rng=np.random.default_rng(6291653)
    d=visits();d.to_csv(OUT/'rv_visits.csv',index=False);valid=d[d.use]
    z=np.load(OUT/'bridge_weak.npz');p=z['physical'];w=np.load(OUT/'weights_weak.npz')['M1'].sum(1)
    info=[];t=Velocity(valid)
    for key,fit in [('primary',t),('plate',Velocity(valid,plate=True)),('high_snr',Velocity(valid[valid.SNR>=10])),('broad_K',Velocity(valid,scale=1))]:
        L=np.array([logsumexp(fit.terms(*v)[0]) for v in p[:,6:9]])
        if key=='primary':factor=L
        ww=norm(np.log(w)+L)
        info.append(dict(case=key,n=len(fit.t),ess=1/(ww@ww),rho=hier_events.quantile(p[:,0],ww).tolist(),k=hier_events.quantile(p[:,7],ww).tolist()))
    draw=rng.normal(0,.1,(8192,2));draw=draw[np.hypot(*draw.T)<1]
    terms=[t.terms(*pair) for pair in draw]
    lw=np.array([v[0] for v in terms]);joint=norm(lw.ravel())
    idx=rng.choice(len(joint),20000,p=joint);i,j=np.unravel_index(idx,lw.shape)
    mu=np.array([v[1] for v in terms])[i,j];sd=np.array([v[2] for v in terms])[i,j]
    K=truncnorm.rvs(-mu/sd,np.inf,loc=mu,scale=sd,random_state=rng)
    wv=joint.reshape(lw.shape).sum(1);uni=np.ones(len(draw))/len(draw)
    rv_only={key:hier_events.quantile(vals,weights).tolist() for key,vals,weights in [
        ('prior_h',draw[:,0],uni),('prior_k',draw[:,1],uni),('rv_h',draw[:,0],wv),('rv_k',draw[:,1],wv)]}
    fin=Velocity(valid,nodes=64)
    convergence=max(abs(logsumexp(fin.terms(*v)[0])-logsumexp(t.terms(*v)[0])) for v in p[::8,6:9])
    rv_only.update(K_kms=np.quantile(K,[.025,.16,.5,.84,.975]).tolist(),jitter_kms=np.quantile(t.jitter[j],[.025,.16,.5,.84,.975]).tolist(),
        rv_log_BF_vs_constant=float(logsumexp(lw)-np.log(len(draw))-logsumexp(t.base)),max_loglike_quadrature_error=convergence,
        kl_rv_posterior_vs_prior_nats=float(wv@np.log(wv/uni)),sensitivity=info)
    (OUT/'rv_result.json').write_text(json.dumps(rv_only,indent=2))
    # Extra column supplies the weak photometric proposal denominator divided by the
    # RV likelihood. The original 30 prediction channels stay on the photometric scale.
    L=z['log'];ref=L[:,:,[4]].copy();ref[:,0,0]-=factor
    np.savez_compressed(OUT/'bridge_rv.npz',physical=p,x=z['x'],log=np.concatenate([L,ref],axis=-1),logrv=factor)
    (OUT/'info_rv.json').write_text((OUT/'info_weak.json').read_text())
    with patch.object(hier_events,'OUT',OUT):hier_events.analyze(850,'rv',reference=30)
    source,row,k,tag=hier_events.identify(850)
    with patch.multiple(hier_predict,OUT=OUT,EventTarget=partial(PhysicalTarget,scenario='weak'),identify=lambda host:(source,row,k,tag)):
        hier_predict.run(850,'rv')

if __name__=='__main__':run()
