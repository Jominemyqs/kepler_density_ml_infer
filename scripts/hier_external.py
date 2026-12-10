"""Post-freeze external forecasts with the archived Gaia selection and error convention."""
import numpy as np
import pandas as pd
from scipy.special import ndtr,logsumexp
from scipy.stats import norm
from population_data import OLD,OUT as PILOT
from hier_events import OUT


def scores(rho,w,y,s):
    def mean_abs(mu,sd):
        z=mu/sd
        return 2*sd*norm.pdf(z)+mu*(2*ndtr(z)-1)
    w=w/w.sum()
    with np.errstate(divide='ignore'):
        lp=logsumexp(np.log(w)+norm.logpdf(y,rho,s))
    return lp,w@mean_abs(y-rho,s)-.5*w@mean_abs(rho[:,None]-rho,s*np.sqrt(2))@w,w@ndtr((y-rho)/s)


def run():
    d=pd.read_csv(OUT/'comparison.csv')
    audit=pd.read_csv(PILOT/'target_audit.csv').set_index('kic')
    gaia=pd.read_csv(OLD/'gaia_screen.csv').set_index('kic')
    records=[]
    for r in d.itertuples():
        a=audit.loc[r.kic];g=gaia.loc[r.kic]
        eligible=a.dr3_eligible and a.dr3_density_available
        rec=dict(host=r.host,model=r.model,eligible=eligible,internal_qualified=r.qualified,cautions=g.gaia_cautions)
        if eligible and r.valid:
            label=r.host if r.method=='archive bridge' else r.method
            rho=np.load(OUT/f'bridge_{label}.npz')['physical'][:,0]
            w=np.load(OUT/f'weights_{label}.npz')[r.model].sum(1)
            y=g.rho_dr3_kg_m3;s=1408*(g.iso_rho_err1-g.iso_rho_err2)/2
            lp,crps,pct=scores(rho,w,y,s)
            rec.update(gaia_rho=y,gaia_sigma=s,median_difference=r.rho50-y,log_density=lp,crps=crps,percentile=pct)
        records.append(rec)
    pd.DataFrame(records).to_csv(OUT/'external.csv',index=False)

if __name__=='__main__':run()

