"""Cache public target evidence and query provenance. No photometric preprocessing."""
import hashlib
import json
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
from archive import ROOT

OUT=ROOT/'data/metadata/koi850_audit'
VIZ='https://vizier.cfa.harvard.edu/viz-bin/asu-tsv'
GAIA='https://gea.esac.esa.int/tap-server/tap/sync'
NEA='https://exoplanetarchive.ipac.caltech.edu/TAP/sync'
def viz(table,**params):
    return VIZ,{'-source':table,'-out.all':'','-out.max':'500',**params}
def tap(url,query):
    return url,dict(REQUEST='doQuery',LANG='ADQL',FORMAT='csv',QUERY=query)

QUERIES={
    'furlan_exact.tsv':viz('J/AJ/153/71',KOI='850'),
    'sophie.tsv':viz('J/A+A/587/A64/table1',KOI='850.01'),
    'gaia_cone.csv':tap(GAIA,"SELECT source_id,ra,dec,phot_g_mean_mag,parallax,parallax_error,ruwe,duplicated_source,visibility_periods_used,astrometric_params_solved,astrometric_excess_noise_sig,ipd_frac_multi_peak,non_single_star,radial_velocity,rv_nb_transits FROM gaiadr3.gaia_source WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',293.87811,41.66177,0.005555556))"),
    'ps.csv':tap(NEA,"SELECT pl_name,hostname,pl_refname,pl_orbper,pl_orbeccen,pl_orbeccenerr1,pl_orbeccenerr2,pl_rvamp,pl_rvamperr1,pl_bmassj,pl_bmassprov,rv_flag,st_radv,st_radverr1 FROM ps WHERE pl_name='Kepler-702 b'"),
    'ps_tables.csv':tap(NEA,"SELECT table_name FROM TAP_SCHEMA.tables WHERE table_name like '%rv%'"),
}

def fetch(item):
    name,(url,params)=item
    address=url+'?'+urlencode(params)
    with urlopen(address,timeout=55) as resp:data=resp.read()
    if b'QUERY_STATUS" value="ERROR' in data or b'<html' in data[:100].lower():raise ValueError(data[:1200])
    (OUT/name).write_bytes(data)
    return dict(file=name,url=address,retrieved=datetime.now(timezone.utc).isoformat(),sha256=hashlib.sha256(data).hexdigest())

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    records=[]
    with ThreadPoolExecutor(max_workers=4) as executor:
        for key,future in [(key,executor.submit(fetch,(key,v))) for key,v in QUERIES.items()]:
            try:records.append(future.result())
            except Exception as e:records.append(dict(file=key,error=str(e),url=QUERIES[key][0],params=QUERIES[key][1]))
    (OUT/'queries.json').write_text(json.dumps(records,indent=2))
    for rec in records:print(rec['file'],rec.get('error','OK'))

if __name__=='__main__': main()
