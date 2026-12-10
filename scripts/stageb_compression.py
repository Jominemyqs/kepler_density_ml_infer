import sys
import numpy as np
from scipy.special import ndtri
from model import scaled_axis
from stageb_sampler import OUT,PILOT,run
from stageb_windows import EventTarget

def archival_pool(m,rng):
    host=m.host.cfg['host']
    path=PILOT.parent/('koi98_full_window/97_check_2400.npz' if host==97 else 'koi98_noise_scale/direct_ou_image.npz')
    with np.load(path) as d:
        phys=d['physical'][:,::7].reshape(-1,d['physical'].shape[-1])
    rho,b,r,q1,q2,h,k,epoch,f,sd=phys[:,:10].T
    cfg=m.host.cfg;p=m.host.planets[0]
    g=(1+k)/np.sqrt(1-h*h-k*k);a=scaled_axis(np.log10(rho),p['NEA_PERIOD'])
    ci=b*(1+k)/(a*(1-h*h-k*k))
    if host==97:
        R=cfg['rcf']+cfg['rcf_sd']*rng.normal(size=len(r));r=r*R
    else:R=f**-.5
    chord=b/(1+r)
    shape=np.log10(rho)+3*np.log10(g)-1.5*np.log10((1+r)**2*(1-chord**2))
    def z(v,key):return (v-p[key])/np.where(v>=p[key],abs(p[key+'_EUP']),abs(p[key+'_ELO']))
    off=(epoch-p['NEA_PERIOD']*86400/(2*np.pi)*h/g**3*ci**2/(1-ci**2))/(3600*p['NEA_DURATION_HR'])
    return np.column_stack([shape,ndtri(q1),ndtri(q2),ndtri(chord),np.log(r),off,z(h,'ECOSW'),z(k,'ESINW'),
        (R-cfg['rcf'])/cfg['rcf_sd'],np.log(sd)])

def main(kic,rep):
    m=EventTarget(kic,rep)
    seed=kic+32+int(rep=='full');rng=np.random.default_rng(seed)
    with np.load(PILOT/'refined'/f'{kic}_source.npz') as d:
        x=d['x'][:,::10].reshape(-1,m.dim-1)
    p=np.column_stack([x,rng.uniform(-7.99,-2.01,len(x))])
    a=archival_pool(m,rng)
    pool=np.vstack([p,a[rng.choice(len(a),len(p),replace=True)]])
    run(m,pool,f"A_{kic}_{rep}",seed,cap=16000)
if __name__=='__main__':main(int(sys.argv[1]),sys.argv[2])
