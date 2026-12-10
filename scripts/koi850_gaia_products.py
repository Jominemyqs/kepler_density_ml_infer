"""Check whether DR3 provides alternative target-level stellar-model diagnostics."""
import json
import pandas as pd
from koi850_evidence import OUT,GAIA,tap,fetch
def archive_tables():
    table='gaiadr3.astrophysical_parameters'
    names=['source_id','teff_gspphot','logg_gspphot','logg_gspphot_lower','logg_gspphot_upper',
           'radius_gspphot','radius_gspphot_lower','radius_gspphot_upper','libname_gspphot','flags_gspphot',
           'mass_flame','mass_flame_lower','mass_flame_upper','radius_flame','radius_flame_lower',
           'radius_flame_upper','flags_flame','logg_gspspec','flags_gspspec']
    schema=fetch(('apsis_schema.csv',tap(GAIA,f"SELECT column_name FROM TAP_SCHEMA.columns WHERE table_name='{table}'")))
    actual=set(pd.read_csv(OUT/'apsis_schema.csv').column_name)
    cols=[key for key in names if key in actual]
    assert len(cols)>9
    data=fetch(('apsis.csv',tap(GAIA,f"SELECT {','.join(cols)} FROM {table} WHERE source_id=2077424210192781440")))
    (OUT/'apsis_queries.json').write_text(json.dumps([schema,data],indent=2))

def joint(refresh=False):
    import numpy as np
    from astropy.constants import G,R_sun
    from koi850_fit import OUT as RESULTS
    params=dict(ID='Gaia DR3 2077424210192781440',RELEASE='Gaia DR3',RETRIEVAL_TYPE='MCMC_GSPPHOT',
                FORMAT='CSV',DATA_STRUCTURE='DATAMODEL_STANDARD')
    path=OUT/'gspphot_joint.csv'
    if refresh or not path.exists():fetch((path.name,('https://gea.esac.esa.int/data-server/data',params)))
    d=pd.read_csv(path)
    assert len(d)>0 and d.source_id.eq(2077424210192781440).all()
    rho=3*10**d.logg/(100*4*np.pi*G.value*R_sun.value*d.radius)
    import hashlib
    from urllib.parse import urlencode
    (RESULTS/'gspphot_check.json').write_text(json.dumps(dict(n=len(d),rho=np.quantile(rho,[.025,.16,.5,.84,.975]).tolist(),
        corr_logg_radius=d.logg.corr(d.radius),url='https://gea.esac.esa.int/data-server/data?'+urlencode(params),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest()),indent=2))
if __name__=='__main__':
    archive_tables()
    joint(refresh=True)
