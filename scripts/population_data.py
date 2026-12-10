"""Host-level inventory and independent chronological folded data for the curated release."""
import hashlib
import io
import json
from zipfile import ZipFile

import numpy as np
import pandas as pd
from astropy.io import fits
from stellar_observations import ROOT, OUT as OLD, archive
from inventory import koi

OUT = ROOT/'results/population_pilot'
PILOT = (97, 98, 196, 22, 10, 131, 421, 929, 809, 3913, 124, 153)
EXPOSURE = dict(SC=58.8488, LC=29.4244*60)
FIELDS = ('NEA_PERIOD','NEA_T0_BKJD','NEA_DURATION_HR','NEA_ROR','NEA_IMPACT',
          'ECOSW','ESINW','ECOSW_ELO','ECOSW_EUP','ESINW_ELO','ESINW_EUP','ECC_PRIOR_PARAM')

def finite(v):
    return float(v) if np.isfinite(v) else None

def observed(h, tag, r):
    d = h[tag].data
    valid = d['FLAG']==0
    t, dt, flux, err = [np.asarray(d[n][valid], float) for n in ('TIME','DT','FLUX_DET','FLUX_DET_ERR')]
    epoch = d['EPOCH'][valid].astype(int)
    if not np.all(np.isfinite(t+dt+flux+err) & (err>0)):
        raise ValueError(tag+' invalid input')
    period, dur = r['NEA_PERIOD'], r['NEA_DURATION_HR']/24
    np.testing.assert_allclose(t-dt,r['NEA_T0_BKJD']+period*epoch,rtol=0,atol=1.e-7)
    oot = ~d['IN_TRANSIT'][valid].astype(bool)
    z=(flux-1)/err
    step=EXPOSURE[r['USE_CADENCE']]/86400
    gap=np.diff(t)
    pair=(epoch[:-1]==epoch[1:]) & oot[:-1] & oot[1:] & (gap>0) & (gap<1.5*step)
    lag=np.corrcoef(z[:-1][pair],z[1:][pair])[0,1] if pair.sum()>2 else np.nan
    inner=abs(dt)<.3*dur
    depth=np.median(flux[oot])-np.median(flux[inner]) if inner.any() else np.nan
    edges=np.linspace(-.5*dur,.5*dur,21)
    coverage=np.mean(np.histogram(dt,edges)[0]>0)
    s=h['SEGMENTS'].data
    same=(s['KOI']==tag)&(s['CADENCE']==r['USE_CADENCE'])
    np.testing.assert_array_equal(np.unique(epoch),s['EPOCH'][same & s['USED']])
    flags,counts=np.unique(d['FLAG'],return_counts=True)
    meta=dict(used_events=len(np.unique(epoch)),considered_events=int(same.sum()),clean_points=len(t),
              flag_counts=json.dumps(dict(zip(map(str,flags),map(int,counts)))),phase_coverage=coverage,
              oot_sd=np.std(z[oot]),oot_lag1=lag,adjacent_pairs=pair.sum(),
              depth_ppm=1e6*depth,approx_white_snr=depth*np.sqrt(np.sum(err[inner]**-2)),
              photometric_density_proxy=(period*86400/(np.pi*dur*86400))**3*3*np.pi/(6.6743e-11*(period*86400)**2),
              baseline_days=t.max()-t.min(),max_event_gap_days=np.diff(np.unique(epoch)).max()*period if len(np.unique(epoch))>1 else np.nan)
    keep=abs(dt)<min(1.25*dur,r['T_OOT'])
    return meta,(t[keep],dt[keep],flux[keep],err[keep],oot[keep],epoch[keep])

def fold(obs, config, cut, duplicate):
    t,dt,y,s,oot,ep=obs
    ok=~np.isin(t,duplicate)
    t,dt,y,s,oot,ep=[v[ok] for v in obs]
    events,idx=np.unique(ep,return_inverse=True)
    tc=config['NEA_T0_BKJD']+events*config['NEA_PERIOD']
    half=config['window']
    split=np.searchsorted(cut,tc)
    for boundary in cut:
        split[abs(tc-boundary)<=config['release_width']]=-1
    edges=np.linspace(-half,half,25);bins=np.clip(np.searchsorted(edges,dt)-1,0,23)
    cal=(split[idx]==0)&oot
    z=(y-1)/s
    step=EXPOSURE[config['cadence']]/86400
    consecutive=cal[:-1]&cal[1:]&(ep[:-1]==ep[1:])&(np.diff(t)>0)&(np.diff(t)<1.5*step)
    lag=np.corrcoef(z[:-1][consecutive],z[1:][consecutive])[0,1] if consecutive.sum()>=3 else np.nan
    w=s**-2
    def cell(weights):
        return np.bincount(idx*24+bins,weights=weights,minlength=len(tc)*24).reshape(-1,24)
    W=cell(w);F=cell(w*(y-1))/np.maximum(W,1.e-30)
    C=W[split==0];Z=np.sqrt(C)*(F[split==0]-(F[split==0]*C).sum(0)/np.maximum(C.sum(0),1.e-30))
    Z/=np.sqrt(np.maximum((C>0).sum(0)-1,1))
    cov=.5*np.eye(24)+.5*Z.T@Z
    out=dict(cal_oot_points=int(cal.sum()),cal_oot_sd=np.std(z[cal]),cal_oot_lag1=lag,cal_oot_pairs=int(consecutive.sum()),edges=edges,epoch=events,split=split,cut=cut,calibration_cov=cov,duplicate_points=int((~ok).sum()))
    if any((split==i).sum()<n for i,n in enumerate((8,10,5))):
        raise ValueError('insufficient events across chronological blocks')
    for side,code in [('fit',1),('test',2)]:
        sel=split==code;weights=W[sel].sum(0)
        use=(weights>0)&((C>0).sum(0)>=3)
        if use.sum()<16 or not (use[:12].any() and use[12:].any()):
            raise ValueError('insufficient calibrated bins')
        loads=np.sqrt(W[sel][:,use])/weights[use]
        out[side+'_cov']=cov[np.ix_(use,use)]*(loads.T@loads)
        out[side+'_y']=(W[sel]*F[sel]).sum(0)[use]/weights[use]+1
        out[side+'_bins']=np.flatnonzero(use)
        for order in (6,12):
            times=[];prob=[]
            for b in np.flatnonzero(use):
                ix=np.flatnonzero(sel[idx]&(bins==b));ix=ix[np.argsort(dt[ix])]
                groups=np.array_split(ix,min(order,len(ix)))
                tt=[np.average(dt[g],weights=w[g]) for g in groups];ww=[w[g].sum()/weights[b] for g in groups]
                times.append(tt+[tt[-1]]*(order-len(tt)));prob.append(ww+[0.]*(order-len(ww)))
            out[f'{side}_t{order}']=times;out[f'{side}_w{order}']=prob
    return out

def prepare():
    for directory in ['config','observations','chains']:
        (OUT/directory).mkdir(parents=True,exist_ok=True)
    cat=ROOT/'data/catalog'
    m=pd.read_csv(cat/'release67/manifest.csv').query("sample=='primary'")
    a=m.merge(pd.read_csv(cat/'current_data_audit.csv'),on=['koi','kic'],validate='one_to_one')
    a=a.merge(pd.read_csv(OLD/'imaging_inventory.csv'),on=['koi','kic'],validate='one_to_one')
    a=a.merge(pd.read_csv(OLD/'gaia_screen.csv',dtype={'dr3_source_id':str})[['koi','kic','gaia_cautions','dr3_source_id']],on=['koi','kic'],validate='one_to_one').set_index('koi')
    with ZipFile(archive()) as z:
        name=next(k for k in z.namelist() if '67KOI_transit' in k);raw=z.read(name)
    sha=hashlib.sha256(raw).hexdigest()
    assert sha==json.loads((cat/'release67/release.json').read_text())['members'][name]
    audits=[];hosts={};phot={};design=[]
    with fits.open(io.BytesIO(raw)) as h:
        for r in h['TARGETS'].data:
            tag=r['KOI'];key=koi(tag[4:]);v=a.loc[key];kic=int(r['KIC'])
            assert kic==v.kic
            host=int(key[1:6]);cad=r['USE_CADENCE'];source=r['ECC_PRIOR_SOURCE']
            meta,curves=observed(h,tag,r)
            group=v['group'];prior=({'tidal':'population exponential','multiplanet':'population Rayleigh'}.get(group,'joint Kepler primary/secondary summary'))
            p={n:finite(r[n]) for n in FIELDS}
            p.update(koi=key,tag=tag,cadence=cad,source=source,group=group,
                     release_width=float(r['T_OOT']),window=min(1.25*r['NEA_DURATION_HR']/24,r['T_OOT']))
            cfg=hosts.setdefault(kic,dict(kic=kic,host=host,release_sha256=sha,rcf=finite(v.Avg),
                    rcf_sd=finite(v.e_Avg),pilot=host in PILOT,planets=[]))
            cfg['protocol']='../protocol.md'
            cfg['planets'].append(p)
            if cfg['pilot']:phot[key]=curves
            audits.append(dict(koi=key,kic=kic,host=host,group=group,source=source,prior_class=prior,
                audited_external={1:'HIRES+SOPHIE and Spitzer timing',196:'SOPHIE and Q1/Q2 published timing'}.get(host,'not individually audited'),
                cadence=cad,quarters=r[cad+'_QUARTERS'],catalog_snr=r['SNR_'+cad],catalog_impact=r['NEA_IMPACT'],
                catalog_disposition=v.cum_koi_disposition,archive_ttv=v.ps_ttv_flag,archive_nplanets=v.ps_sy_pnum,imaging_companions=v.Nc,imaging_rcf=v.Avg,imaging_rcf_sd=v.e_Avg,
                min_lc_crowdsap=v.nea_lc_crowdsap_min,dr3_id=v.dr3_source_id,
                dr3_eligible=v.candidate_after_imaging,dr3_density_available=v.gaia_dr3_density_available,dr3_cautions=v.gaia_cautions,
                seismic=v.seismic_benchmark,source_note=r['NOTE'],pilot=host in PILOT,**meta))
    assert len(audits)==67 and len(hosts)==58 and sum(len(c['planets'])==2 for c in hosts.values())==9
    for cfg in hosts.values():
        ps=cfg['planets'];cfg['joint']=len(ps)>1
        cfg['reference']='audited RV and clock' if cfg['host'] in (1,196) else ps[0]['source']
        (OUT/'config'/f"{cfg['kic']}.json").write_text(json.dumps(cfg,indent=2,allow_nan=False))
        if not cfg['pilot']:continue
        events=np.unique(np.concatenate([p['NEA_T0_BKJD']+p['NEA_PERIOD']*np.unique(phot[p['koi']][-1]) for p in ps]))
        cut=np.quantile(events,[.20,.75])
        dup=np.intersect1d(*(phot[p['koi']][0] for p in ps)) if len(ps)==2 else []
        for p in ps:
            try:
                d=fold(phot[p['koi']],p,cut,dup)
                np.savez_compressed(OUT/'observations'/f"{p['koi']}.npz",**d)
                design.append(dict(kic=cfg['kic'],koi=p['koi'],status='ready',cal=sum(d['split']==0),fit=sum(d['split']==1),test=sum(d['split']==2),
                                   **{k:v for k,v in d.items() if k.startswith('cal_oot')},crossing=sum(d['split']==-1),duplicates=d['duplicate_points'],boundary1=cut[0],boundary2=cut[1]))
            except ValueError as exc:design.append(dict(kic=cfg['kic'],koi=p['koi'],status=str(exc)))
    df=pd.DataFrame(audits)
    df['joint']=df.kic.duplicated(keep=False)
    df['noise_warning']=(abs(df.oot_lag1)>.1)|~df.oot_sd.between(.8,1.2)
    df.to_csv(OUT/'target_audit.csv',index=False)
    pd.DataFrame(design).to_csv(OUT/'split.csv',index=False)
    df.groupby(['kic','host'],as_index=False).agg(kois=('koi',','.join),group=('group','first'),cadences=('cadence',lambda x:','.join(sorted(set(x)))),
        n_planets=('koi','size'),min_snr=('catalog_snr','min'),noise_warning=('noise_warning','max'),dr3_eligible=('dr3_eligible','all'),
        seismic=('seismic','max'),imaging_rcf=('imaging_rcf','first'),pilot=('pilot','first')).to_csv(OUT/'hosts.csv',index=False)
if __name__=='__main__':prepare()

