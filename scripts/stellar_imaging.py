"""Extract the relevant imaging-catalog rows. Missing entries are not contrast limits."""
import sys
import hashlib
import json
from pathlib import Path
import pandas as pd
from stellar_observations import OUT, TARGETS

def extract(path):
    table=pd.read_csv(path,sep='\t',comment='#',dtype=str)
    table=table[table.Orbit.str.strip()=='primary'].copy()
    table['koi']=table.KOI.astype(int)
    release=pd.read_csv(OUT/'gaia_screen.csv')
    release['host_koi']=release.koi.str.extract(r'K0*(\d+)\.').astype(int)
    rows=release[['koi','kic','host_koi','screen_pass']].merge(table[['koi','Nc','Avg','e_Avg']].rename(columns={'koi':'host_koi'}),how='left',on='host_koi')
    rows['candidate_after_imaging']=rows.screen_pass & rows.Nc.isna()
    rows.to_csv(OUT/'imaging_inventory.csv',index=False)
    (OUT/'imaging_provenance.json').write_text(json.dumps(dict(url='https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?-source=J/AJ/153/71/companions&-out.all&-out.max=4000',data_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),counts=len(table),used='primary-host rows of Table 9; no row gives no contrast limit'),indent=2))
    ids=table[table.koi.isin(TARGETS)]
    ids[['koi','Nc','Avg','e_Avg']].rename(columns={'Nc':'companions','Avg':'rcf','e_Avg':'sigma_rcf'}).to_csv(OUT/'imaging_companions.csv',index=False)
if __name__=='__main__':extract(sys.argv[1])
