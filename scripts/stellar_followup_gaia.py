"""Apply the frozen host selection, then run the common folded physical benchmark."""
import hashlib
import io
import json
import sys
from zipfile import ZipFile
import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.stats import chi2
from scipy.special import softmax
from stellar_observations import ROOT,OUT as OLD,archive,make_fold,BINS
from stellar_mcmc import Fit,sample
from stellar_scoring import external,held_score,prediction,LEVELS
OUT=ROOT/'results/stellar_followup'

def select():
    d=pd.read_csv(ROOT/'data/catalog/release67/manifest.csv')
    for table,cols in [(OLD/'imaging_inventory.csv',['screen_pass','candidate_after_imaging']),
                       (ROOT/'data/catalog/original_sample.csv',['joint_fit']),
                       (ROOT/'data/catalog/current_data_audit.csv',['cum_koi_disposition'])]:
        d=d.merge(pd.read_csv(table,usecols=['koi','kic',*cols]),on=['koi','kic'],validate='one_to_one')
    old_hosts=set(d.loc[d.koi.isin(['K00022.01','K00127.01']),'kic'])
    keep=(d.candidate_after_imaging & (d['sample']=='primary') & ~d.seismic_benchmark &
          ~d.kic.isin(old_hosts) & ~d.joint_fit & d.cum_koi_disposition.ne('FALSE POSITIVE') & (d.used>=20))
    ranked=d[keep].assign(sc=lambda x:x.cadence.eq('SC')).sort_values(['sc','used','koi'],ascending=[False,False,True]).drop_duplicates('kic')
    names=ranked.koi.iloc[:3].tolist()
    d['eligible']=keep;d['selected']=d.koi.isin(names)
    d.drop(columns=['fits_paper_logrho','fits_paper_b','fits_paper_ror']).to_csv(OUT/'gaia_selection.csv',index=False)
    return names

def prepare():
    names=select()
    audit=pd.read_csv(ROOT/'data/catalog/current_data_audit.csv').set_index('koi')
    with ZipFile(archive()) as z:
        key=next(k for k in z.namelist() if '67KOI_transit' in k)
        raw=z.read(key)
    assert hashlib.sha256(raw).hexdigest()==json.loads((ROOT/'data/catalog/release67/release.json').read_text())['members'][key]
    with fits.open(io.BytesIO(raw)) as h:
        for name in names:
            tag='KOI-'+str(int(name[1:6]))+name[-3:];i=int(name[1:6])
            r=next(v for v in h['TARGETS'].data if v['KOI']==tag)
            a=audit.loc[name];assert r['KIC']==a.kic and r['USE_CADENCE']=='SC' and name.endswith('.01')
            d=h[tag].data;dur=r['NEA_DURATION_HR']/24;width=min(dur*1.35,r['T_OOT']*.999)
            ok=(d['FLAG']==0)&(abs(d['DT'])<width)
            fold=make_fold(*(np.asarray(d[k][ok],float) for k in ('DT','FLUX_DET','FLUX_DET_ERR')),
                           d['EPOCH'][ok],np.linspace(-width,width,BINS+1))
            np.savez_compressed(OUT/f'observation_{i}.npz',**fold,duration=dur)
            keys=['NEA_PERIOD','NEA_T0_BKJD','NEA_DURATION_HR','NEA_ROR','NEA_IMPACT','ECOSW','ECOSW_ELO','ECOSW_EUP','ESINW','ESINW_ELO','ESINW_EUP']
            row={k:float(r[k]) for k in keys}
            row.update(kic=int(a.kic),ld=[a.cum_koi_ldm_coeff1,a.cum_koi_ldm_coeff2],ecc_source=r['ECC_PRIOR_SOURCE'])
            (OUT/f'physics_{i}.json').write_text(json.dumps(row,indent=2))

def infer(i,mode):
    m=Fit(i,mode,data_dir=OUT)
    path=OUT/f'gaia_{i}_{mode}'
    if path.with_suffix('.json').exists() and json.loads(path.with_suffix('.json').read_text())['passed']:return
    for steps in (3000,10000,24000):
        x,p,meta=sample(m,steps,319605+71*i+steps+sum(map(ord,mode)))
        np.savez_compressed(path.with_suffix('.npz'),x=x,physical=p)
        path.with_suffix('.json').write_text(json.dumps(meta,indent=2))
        if meta['passed']:break

def scores():
    g=pd.read_csv(OLD/'gaia_screen.csv').set_index('koi');rows=[]
    for f in sorted(OUT.glob('gaia_*_event_*.npz')):
        _,i,_,law=f.stem.split('_');i=int(i);mode='event_'+law
        meta=json.loads(f.with_suffix('.json').read_text());d=np.load(f);rho=d['physical'][:,:,0];x=d['x']
        m=Fit(i,mode,'test',data_dir=OUT)
        sel=x.reshape(-1,x.shape[-1]);sel=sel[np.linspace(0,len(sel)-1,384,dtype=int)]
        mu=prediction(m,sel);pp=held_score(m,mu)
        white_q=np.sum((mu-m.y)**2/np.diag(m.d['test_white']),axis=1)
        train=Fit(i,mode,data_dir=OUT);fine_train=Fit(i,mode,order=12,data_dir=OUT)
        weights=softmax([fine_train.logp(v)-train.logp(v) for v in sel])
        physical=np.array([train.unpack(v)[1][0] for v in sel])
        ix=np.argsort(physical)
        corrected=np.interp(.5,np.cumsum(weights[ix])-.5*weights[ix],physical[ix])
        r=g.loc[f'K{i:05d}.01'];ext=external(rho,r.rho_dr3_kg_m3,1408*(r.iso_rho_err1-r.iso_rho_err2)/2,np.random.default_rng(4200+i))
        q=np.quantile(rho,LEVELS)
        fine=Fit(i,mode,'test',12,data_dir=OUT)
        rows.append(dict(koi=i,kic=m.row['kic'],mode=mode,ecc_source=m.row['ecc_source'],passed=meta['passed'],
                         rhat=meta['max_rhat'],ess=meta['min_ess'],grazing=np.mean(d['physical'][:,:,1]+d['physical'][:,:,2]>1),
                         lo95=q[0],lo68=q[1],median=q[2],hi68=q[3],hi95=q[4],
                         calibration_events=sum(m.d['split']==0),white_test_tail=np.mean(chi2.sf(white_q,len(m.y))),
                         integration_weight_ess_fraction=1/(len(sel)*(weights@weights)),integration_median_shift=corrected-np.median(physical),
                         test_events=sum(m.d['split']==2),fit_events=sum(m.d['split']==1),**pp,**ext,
                         fine_max_sigma=np.max(abs(prediction(m,sel[:32])-prediction(fine,sel[:32]))/np.sqrt(np.diag(m.cov)))))
    pd.DataFrame(rows).to_csv(OUT/'gaia_scores.csv',index=False)

if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='score':scores()
    else:
        for mode in ['event_free','event_eclipse']:infer(int(sys.argv[1]),mode)

