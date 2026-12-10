"""Freeze the TrES-2 time windows and raw RV inventory."""
import hashlib
import io
import json
import platform
import sys
from importlib.metadata import version
from zipfile import ZipFile
import numpy as np
import pandas as pd
from astropy.io import fits
from stellar_observations import ROOT, archive

OUT=ROOT/'results/koi1_orbit'
SRC=ROOT/'data/metadata/koi1_orbit'
ROW=json.loads((ROOT/'results/stellar_validation/physics_1.json').read_text())
P=ROW['NEA_PERIOD']
T0=2454833+ROW['NEA_T0_BKJD']
def environment():
    packages=['numpy','scipy','emcee','batman-package','pandas','astropy','matplotlib']
    meta=dict(python=sys.version.split()[0],platform=platform.platform(),machine=platform.machine(),
              libraries={name:version(name) for name in packages},
              source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in sorted(SRC.iterdir()) if p.is_file()})
    (OUT/'environment.json').write_text(json.dumps(meta,indent=2))

def prepare_windows(target,out):
    with ZipFile(archive()) as z:
        name=next(n for n in z.namelist() if '67KOI_transit' in n)
        raw=z.read(name)
    sha=hashlib.sha256(raw).hexdigest()
    assert sha==json.loads((ROOT/'data/catalog/release67/release.json').read_text())['members'][name]
    with fits.open(io.BytesIO(raw)) as h:
        r=next(row for row in h['TARGETS'].data if row['KOI']==f'KOI-{target}.01')
        assert r['USE_CADENCE']=='SC'
        s=h['SEGMENTS'].data;s=s[(s['KOI']==r['KOI']) & s['USED']]
        d=h[r['KOI']].data;mask=d['FLAG']==0
        epoch,event=np.unique(d['EPOCH'][mask],return_inverse=True)
        np.testing.assert_array_equal(s['EPOCH'],epoch)
        q=pd.read_csv(ROOT/'data/metadata/quarterly_metadata.csv')
        q=q[(q.star_id==r['KIC'])&(q.targettype.str.strip()=='long cadence')]
        quarters=np.array([q.loc[(q.start_time<=v)&(q.end_time>=v),'quarter'].item() for v in s['TC_PRED']])
        data={key:np.asarray(d[key][mask],float) for key in ['TIME','DT','FLUX','FLUX_ERR']}
        np.testing.assert_allclose(data['TIME']-s['TC_PRED'][event],data['DT'],atol=1e-8)
        np.savez_compressed(out/f'data_{target}.npz',**data,epoch=epoch,event=event,order=s['POLY_ORDER'].astype(int),
                            quarter=quarters,width=r['T_OOT'],in_transit=d['IN_TRANSIT'][mask])
    return name,sha,epoch,event,quarters,int(r['KIC'])

def prepare():
    OUT.mkdir(exist_ok=True,parents=True)
    environment()
    name,sha,epoch,event,quarters,kic=prepare_windows(1,OUT)
    assert kic==11446443
    records=[]
    for line in (SRC/'hires.tsv').read_text().splitlines():
        col=line.split()
        if len(col)==5 and col[-1]=='TRES-2' and col[0].isdigit():
            records.append(('HIRES',*map(float,col[1:4])))
    assert len(records)==18
    for v in pd.read_csv(SRC/'sophie.csv').itertuples():
        records.append(('SOPHIE',2450000+v.bjd_minus_2450000,1000*v.rv_kms,1000*v.error_kms))
    rv=pd.DataFrame(records,columns=['instrument','bjd','rv','error'])
    rv['dt_days']=(rv.bjd-T0+P/2)%P-P/2
    rv['use']=abs(rv.dt_days)>.065
    rv.to_csv(OUT/'rv_design.csv',index=False)
    manifest=dict(source=name,sha256=sha,kic=11446443,n_points=len(event),n_events=len(epoch),
                  quarters=np.unique(quarters).tolist(),holdout='last chronological third of distinct observed quarters (rounded up)',
                  rv_kept=rv[rv.use].instrument.value_counts().to_dict(),rv_mask_days=.065)
    print(manifest,flush=True)
    (OUT/'design.json').write_text(json.dumps(manifest,indent=2))
if __name__=='__main__':prepare()

