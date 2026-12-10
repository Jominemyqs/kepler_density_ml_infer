"""Post-fit eligibility, evidence warnings and separation of unscorable external references."""
import numpy as np
import pandas as pd
from stageb_sampler import OUT,PILOT
from population_data import OLD

def run():
    sel=pd.read_csv(OUT/'selection.csv').query("status=='blind validation'")
    des=pd.read_csv(OUT/'blind_design.csv')
    a=pd.read_csv(PILOT/'target_audit.csv')
    g=pd.read_csv(OLD/'gaia_screen.csv')
    h=pd.read_csv(OUT/'blind_hosts.csv')
    rows=[]
    for r in sel.itertuples():
        group=a[a.kic==r.kic];dr=g[g.kic==r.kic].iloc[0];ell=h[h.kic==r.kic].iloc[0]
        eligible=group.dr3_eligible.all() and group.dr3_density_available.all()
        notes=[]
        if r.source.startswith(('Coughlin','Shabram')):notes.append('published Kepler transit/occultation marginals; joint covariance and independence unresolved')
        else:notes.append('population eccentricity assumption; no individual orbit measurement')
        if np.isfinite(r.image):notes.append('primary-host imaging conversion and aperture assumptions')
        else:notes.append('unit host flux assumed; unknown third light')
        if r.crowd<.97:notes.append('LC minimum CROWDSAP below 0.97')
        if r.impact>=.9:notes.append('catalog impact above 0.9; geometry risk')
        rows.append(dict(kic=r.kic,host=r.host,kois=','.join(group.koi),seismic=group.seismic.any(),dr3_available=group.dr3_density_available.all(),
            dr3_eligible=bool(eligible),reference=dr.rho_dr3_kg_m3 if eligible else np.nan,
            measurement_sd=1408*(dr.iso_rho_err1-dr.iso_rho_err2)/2 if eligible else np.nan,
            screen_reason=dr.gaia_cautions,conditional_density_released=bool(ell.released),notes='; '.join(notes)))
    pd.DataFrame(rows).to_csv(OUT/'blind_provenance.csv',index=False)
if __name__=='__main__':run()
