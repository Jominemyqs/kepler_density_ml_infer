"""Prepare independent event subsets from the immutable Chengnuo release."""
import hashlib
import io
import json
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from astropy.io import fits
from archive import ROOT
from inventory import koi

OUT = ROOT / 'results/stellar_validation'
OUT.mkdir(exist_ok=True)
SEISMIC=(1,5,97,98)
EXTENSION=(22,127)
TARGETS=SEISMIC+EXTENSION
BINS=68
MODES=('white_fixed','white_free','white_eclipse','event_eclipse')
def archive():
    return Path(os.environ.get('KEPLER_CURATED_ZIP',Path.home()/'Downloads/drive-download-20261204T215443Z-1-001.zip'))
def label(i): return f'KOI-{i}.01'

def make_fold(dt, y, error, epoch, edges):
    if not (np.all(np.isfinite(dt)) and np.all(np.isfinite(y)) and np.all(np.isfinite(error)) and np.all(error>0)):
        raise ValueError('invalid retained flux, uncertainty, or time')
    if np.any(dt<edges[0]) or np.any(dt>=edges[-1]):
        raise ValueError('time outside requested phase bins')
    nb=len(edges)-1
    ev,ei=np.unique(epoch,return_inverse=True)
    bi=np.searchsorted(edges,dt,side='right')-1
    weight=error**-2
    key=ei*nb+bi
    def cell(value):return np.bincount(key,weights=value,minlength=len(ev)*nb).reshape(-1,nb)
    W=cell(weight)
    F=cell(weight*(y-1))/np.where(W>0,W,1)
    # Five chronological blocks, each with a calibration, inference and held-out stretch.
    split=np.empty(len(ev),int)
    for chunk in np.array_split(np.arange(len(ev)),5):
        k=max(1,round(len(chunk)*.2))
        split[chunk]=1;split[chunk[:k]]=0;split[chunk[-k:]]=2
    C=W[split==0];Z=np.sqrt(C)*(F[split==0]-(C*F[split==0]).sum(0)/np.maximum(C.sum(0),1e-300))
    count=(C>0).sum(0)
    if count.min()<3:raise ValueError('insufficient noise calibration coverage')
    Z/=np.sqrt(count-1)
    cov=.5*(Z.T@Z)+.5*np.eye(nb)
    result=dict(edges=edges,epochs=ev,event_flux=F,event_weight=W,split=split,calibration_cov=cov)
    subsets={'fit':split==1,'test':split==2}
    for j,chunk in enumerate(np.array_split(np.arange(len(ev)),5)):
        subsets[f'block{j+1}']=(split==2) & np.isin(np.arange(len(ev)),chunk)
    for side,selected in subsets.items():
        total=W[selected].sum(0)
        if np.any(total<=0):raise ValueError(f'missing phase coverage in {side}')
        result[side+'_y']=1+(W[selected]*F[selected]).sum(0)/total
        result[side+'_white']=np.diag(1/total)
        loads=np.sqrt(W[selected])/total
        result[side+'_event']=cov*(loads.T@loads)
        points=np.flatnonzero(selected[ei])
        result[side+'_npoints']=len(points)
        for order in ((4,12) if side in ('fit','test') else (4,)):
            nodes=[]; prob=[]
            for b in range(nb):
                ix=points[bi[points]==b];ix=ix[np.argsort(dt[ix])]
                groups=np.array_split(ix,order)
                if any(len(k)==0 for k in groups):raise ValueError('empty quadrature cell')
                nodes.append([np.average(dt[k],weights=weight[k]) for k in groups])
                prob.append([weight[k].sum()/total[b] for k in groups])
            result[f'{side}_t{order}']=np.array(nodes);result[f'{side}_p{order}']=np.array(prob)
    return result

def prepare():
    release=json.loads((ROOT/'data/catalog/release67/release.json').read_text())
    audit=pd.read_csv(ROOT/'data/catalog/current_data_audit.csv')
    manifest=pd.read_csv(ROOT/'data/catalog/release67/manifest.csv')
    z=ZipFile(archive())
    def member(key):
        name=next(n for n in z.namelist() if key in n);raw=z.read(name)
        assert hashlib.sha256(raw).hexdigest()==release['members'][name]
        return io.BytesIO(raw)
    g=pd.read_csv(member('GaiaDR3_69'),dtype={'dr3_source_id':'string'})
    g['koi']=g.KOI.map(lambda k:koi(k.replace('KOI-','')))
    g['kic']=g.KIC
    d=manifest.merge(g,on=['koi','kic'],validate='one_to_one').merge(audit,on=['koi','kic'],validate='one_to_one')
    assert len(d)==69
    reasons=[]
    for a in d.itertuples():
        flags=[]
        if a.sample!='primary': flags.append('reserved')
        if not (a.iso_rho>0 and a.iso_rho_err1>0 and a.iso_rho_err2<0): flags.append('no usable DR3 interval')
        if not (0<a.ruwe<1.4 and a.parallax_err>0 and a.parallax/a.parallax_err>=20): flags.append('astrometry insufficient')
        if a.berger_Ncomp!=0: flags.append('nearby Gaia DR2 neighbor or no inventory')
        if not a.nea_lc_crowdsap_min>=.97: flags.append('LC crowding or missing')
        if a.koi in ('K00001.01','K00005.01','K00098.01','K00017.01','K00128.01','K00183.01'):flags.append('known multiplicity/aperture caution')
        reasons.append('|'.join(flags))
    d['gaia_cautions']=reasons
    d['screen_pass']=d.gaia_cautions==''
    d['rho_dr3_kg_m3']=1408*d.iso_rho
    valid=d.iso_rho.notna()
    assert abs(np.log10(d.loc[valid,'rho_dr3_kg_m3'])-d.loc[valid,'LOG10RHO_KGM3']).max()<.0001
    cols=['koi','kic','sample','seismic_benchmark','dr3_source_id','iso_rho','iso_rho_err1','iso_rho_err2','rho_dr3_kg_m3','ruwe','parallax','parallax_err','berger_Ncomp','nea_lc_crowdsap_min','screen_pass','gaia_cautions']
    d[cols].to_csv(OUT/'gaia_screen.csv',index=False)
    for k,group in d.groupby('kic'):
        assert group.dr3_source_id.nunique()<=1 and group.iso_rho.nunique()<=1
    with fits.open(member('4KOI_asteroseismic')) as hs,fits.open(member('67KOI_transit')) as hm:
        for i in TARGETS:
            name=label(i); h=hs if i in SEISMIC else hm
            r=h['TARGETS'].data;row=r[r['KOI']==name][0];meta=d[d.KOI==name].iloc[0];assert meta.kic==row['KIC']
            if i in EXTENSION: assert meta.screen_pass
            data=h[name].data
            if i in SEISMIC:
                assert all(np.array_equal(data[n],hm[name].data[n],equal_nan=True) for n in data.names)
                assert np.isclose(meta.huber_rho,row['RHO_HUBER']) and np.isclose(meta.huber_e_rho,row['RHO_HUBER_EUP'])
            clean=(data['FLAG']==0)
            dur=row['NEA_DURATION_HR']/24
            width=min(1.35*dur,row['T_OOT']*.999)
            keep=clean & (abs(data['DT'])<width)
            f=make_fold(*(np.asarray(data[n][keep],float) for n in ('DT','FLUX_DET','FLUX_DET_ERR')),data['EPOCH'][keep],np.linspace(-width,width,BINS+1))
            oot=clean & ~data['IN_TRANSIT'].astype(bool)
            s=(data['FLUX_DET']-1)/data['FLUX_DET_ERR']
            adjacent=oot[1:]&oot[:-1]&(data['EPOCH'][1:]==data['EPOCH'][:-1])&(np.diff(data['TIME'])<1.5*58.8488/86400)
            f['oot_scatter']=np.std(s[oot]);f['oot_lag1']=np.corrcoef(s[1:][adjacent],s[:-1][adjacent])[0,1]
            f['total_npoints']=np.sum(keep);f['duration']=dur
            np.savez_compressed(OUT/f'observation_{i}.npz',**f)
            assert row['USE_CADENCE']=='SC'
            fields=['NEA_PERIOD','NEA_T0_BKJD','NEA_DURATION_HR','NEA_ROR','NEA_IMPACT','ECOSW','ECOSW_ELO','ECOSW_EUP','ESINW','ESINW_ELO','ESINW_EUP']
            config={k:float(row[k]) for k in fields}
            config.update(kic=int(row['KIC']),ld=[meta.cum_koi_ldm_coeff1,meta.cum_koi_ldm_coeff2],ecc_source=row['ECC_PRIOR_SOURCE'],cadence='SC')
            (OUT/f'physics_{i}.json').write_text(json.dumps(config,indent=2))
    (OUT/'design.json').write_text(json.dumps(dict(seismic=SEISMIC,gaia_extension=EXTENSION,models=MODES,special={'98':'also propagate delta Kp N(.44,.10) under event covariance','1':'also vary contaminating total-light fraction N(.0258,.0008)','5':'also show transparent 25% third light scenario'},baseline='event_eclipse; score every qualified model separately; no external density in fit or selection',gate='four exact MH chains; max split rank/folded Rhat <=1.01 min integrated ESS >=400; PPC separate',provenance=release['archive_sha256']),indent=2))
if __name__=='__main__':prepare()
