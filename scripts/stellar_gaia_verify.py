"""Verify the supplied Gaia-based references against Berger v1 ancillary tables."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from stellar_observations import OUT

def verify(paths):
    if len(paths)!=2:raise ValueError('expected paths to Berger Table 2 and Table 4')
    g = pd.read_csv(OUT / 'gaia_screen.csv', dtype={'dr3_source_id':'string'})
    g['id_starname'] = 'kic' + g.kic.astype(str)
    rows = g[['koi','kic']].copy()
    meta = {}
    for path, index, cols in zip(paths,[2,4],[['dr3_source_id','ruwe','parallax','parallax_err'],['iso_rho','iso_rho_err1','iso_rho_err2']]):
        table = pd.read_csv(path, dtype={'dr3_source_id':'string'})
        merged = g.merge(table[['id_starname',*cols]],on='id_starname',how='left',suffixes=('','_source'),validate='many_to_one')
        for col in cols:
            a,b = merged[col], merged[col+'_source']
            missing = a.isna() & b.isna()
            match = a.eq(b).fillna(False) if col=='dr3_source_id' else np.isclose(a,b,rtol=1e-8,atol=1e-10)
            rows[col] = np.select([missing,match],['both missing','match'],default='differs')
        meta[str(index)] = dict(url=f'https://arxiv.org/src/2301.11338v1/anc/GKTHCatalog_Table{index}.csv',sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    rows.to_csv(OUT/'gaia_source_verification.csv',index=False)
    (OUT/'gaia_provenance.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__': verify(list(map(Path,sys.argv[1:])))
