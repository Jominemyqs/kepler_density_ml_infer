"""Compare the archived KOI-195 fold using independent velocities and common priors."""
import json
import numpy as np
import pandas as pd
from astropy.time import Time
import population_model
import stageb_sampler
from stageb_assess import integration,take,pred_score
from scipy.stats import chi2
from koi1_orbit import RV
from prospective_fit import OLD,OUT,paths
from population_fit import pilot

KIC=11502867
def velocities():
    p=json.loads((OLD/'config'/f'{KIC}.json').read_text())['planets'][0]
    src=pd.read_csv(OUT/'hebrard195_rv.csv')
    src['bjd']=Time(2456000+src.bjdutc_minus2456000.values,format='jd',scale='utc').tdb.jd
    src['rv']=(src.rv_kms+78.84)*1000
    src['error']=src.sigma_kms*1000
    P=p['NEA_PERIOD'];t0=2454833+p['NEA_T0_BKJD']
    off=(src.bjd-t0+.5*P)%P-.5*P
    src['use']=(src.instrument=='HARPS-N') & (abs(off)>(p['NEA_DURATION_HR']/48+src.exposure_s/172800))
    src['phase']=off/P
    src['instrument']=np.where(src.instrument=='HARPS-N',np.where(src.bjdutc_minus2456000<300,'HN-2012','HN-2013'),'SOPHIE')
    src.to_csv(OUT/'orbit195_design.csv',index=False)
    return RV(20,frame=src,period=P),RV(36,frame=src,period=P),t0

class WithRV(population_model.HostModel):
    def __init__(self,rv,clock,fine=False,component_sd=.1):
        self.component_sd=component_sd
        super().__init__(KIC,'weak',fine=fine)
        self.velocity=rv
        self.clock=clock
    def orbit(self,planet,z):
        return tuple(self.component_sd*z)
    def logp(self,x):
        ll=super().logp(x)
        if self.velocity is None or not np.isfinite(ll):return ll
        return ll+self.velocity.loglike(self.component_sd*x[6],self.component_sd*x[7],self.clock)

def run():
    rv,fine_rv,clock=velocities()
    rng=np.random.default_rng(3180195)
    a=np.array([rv.loglike(h,k,clock) for h,k in [(0,0),(.018,-.379),(.006,-.113)]])
    checks=[abs(rv.loglike(h,k,clock)-fine_rv.loglike(h,k,clock)) for h,k in rng.normal(0,.12,(40,2))]
    (OUT/'velocity_checks.json').write_text(json.dumps(dict(delta_vs_circular=(a-a[0]).tolist(),max_quadrature_difference=max(checks)),indent=2))
    with paths(OLD):
        stageb_sampler.OUT=OUT
        rows=[]
        for label,factor,scale in [('weak',None,.1),('velocity',rv,.1),('velocity_wide',rv,.2)]:
            m=WithRV(factor,clock,component_sd=scale)
            tag='orbit195_'+label
            if not (OUT/'chains'/(tag+'.json')).exists():
                pool,_=pilot(m,rng,3819501)
                stageb_sampler.run(m,pool,tag,3819502,cap=16000)
            diag=json.loads((OUT/'chains'/(tag+'.json')).read_text())
            x,ps,allp=take(OUT/'chains'/(tag+'.npz'))
            fine=WithRV(fine_rv if factor else None,clock,True,scale)
            ef,shift=integration(np.array([fine.logp(v)-m.logp(v) for v in x]),ps[:,0])
            test=population_model.HostModel(KIC,'weak','test')
            xt=x.copy();xt[:,6:8]*=scale/.1
            Q=np.array([sum(test.residual(v)[0]**2) for v in xt])
            norm=sum(np.log(np.diag(inv)).sum() for _,_,_,inv in test.parts)-.5*test.nobs*np.log(2*np.pi)
            score,se=pred_score(norm-.5*Q)
            eph=np.hypot(allp[:,:,6],allp[:,:,7])
            ok=diag['passed'] and ef>=.5 and abs(shift)<=.25
            row=dict(model=label,rhat=diag['rhat'],ess=diag['ess'],quad_ef=ef,shift=shift,valid=ok,
                     tail=chi2.sf(Q,test.nobs).mean(),score=score,score_se=se)
            if ok:
                for name,val in [('rho',allp[:,:,0]),('ecc',eph),('h',allp[:,:,6]),('k',allp[:,:,7])]:
                    for suffix,q in zip(['025','16','50','84','975'],np.quantile(val,[.025,.16,.5,.84,.975])):
                        row[name+suffix]=q
            rows.append(row)
        pd.DataFrame(rows).to_csv(OUT/'orbit195.csv',index=False)
if __name__=='__main__':run()

