"""Frozen host-disjoint selection and execution. The runner never reads reference densities."""
import argparse
import hashlib
import json
from contextlib import contextmanager
import numpy as np
import pandas as pd
import population_model
from population_data import observed,fold
from population_fit import pilot
from stageb_sampler import PILOT,OUT,run
from stageb_windows import release,save_window,EventTarget

@contextmanager
def blind_paths():
    previous=population_model.OUT
    try:
        population_model.OUT=OUT
        yield
    finally:population_model.OUT=previous

def select():
    cols=['kic','host','group','pilot','source','cadence','catalog_snr','catalog_impact',
          'photometric_density_proxy','min_lc_crowdsap','imaging_rcf','koi']
    a=pd.read_csv(PILOT/'target_audit.csv',usecols=cols)
    h=a.groupby('kic',as_index=False).agg(host=('host','first'),pilot=('pilot','any'),source=('source','first'),
        cadence=('cadence','first'),snr=('catalog_snr','min'),impact=('catalog_impact','max'),
        proxy=('photometric_density_proxy','median'),crowd=('min_lc_crowdsap','min'),image=('imaging_rcf','first'),n=('koi','size'))
    h['status']=np.where(h.pilot,'development pilot',np.where(h.host.isin([1,5,127,135,186]),'earlier physical fit','eligible unselected'))
    eligible=h[h.status=='eligible unselected'].copy()
    feats=eligible[['snr','impact','proxy','crowd']].rank(pct=True).fillna(.5)
    feats['measured_companion']=eligible.image.notna().astype(float)
    chosen=[]
    for source,cad in [('Coughlin','SC'),('Coughlin','LC'),('WangFord',None),('VanEylen',None),
                       ('Shabram','SC'),('Shabram','LC'),('Shabram',None)]:
        use=eligible.source.str.startswith(source)&~eligible.index.isin(chosen)
        if cad:use &= eligible.cadence==cad
        def key(i):
            dist=min((np.linalg.norm(feats.loc[i]-feats.loc[j]) for j in chosen),default=0.)
            tie=hashlib.sha256(f"23:{eligible.loc[i,'kic']}".encode()).hexdigest()
            return dist,tie
        chosen.append(max(eligible.index[use],key=key))
    h.loc[chosen,'status']='blind validation'
    return h

def prepare():
    if not (OUT/'blind_protocol.md').exists():raise ValueError('missing freeze')
    h=select();h.to_csv(OUT/'selection.csv',index=False);rows=[]
    with release() as f:
        meta={r['KOI']:r for r in f['TARGETS'].data}
        for host in h[h.status=='blind validation'].itertuples():
            cfg=json.loads((PILOT/'config'/f'{host.kic}.json').read_text());ps=cfg['planets']
            curves=[observed(f,p['tag'],meta[p['tag']])[1] for p in ps]
            events=np.unique(np.concatenate([p['NEA_T0_BKJD']+p['NEA_PERIOD']*np.unique(a[-1]) for p,a in zip(ps,curves)]))
            cut=np.quantile(events,[.2,.75]);dup=np.intersect1d(curves[0][0],curves[1][0]) if len(ps)==2 else []
            for p,c in zip(ps,curves):
                try:
                    d=fold(c,p,cut,dup);np.savez_compressed(OUT/'observations'/(p['koi']+'.npz'),**d)
                    noise=not (.8<=d['cal_oot_sd']<=1.2 and abs(d['cal_oot_lag1'])<=.1)
                    risky=noise or (host.cadence=='SC' and host.snr>=1000) or host.image>=1.1 or host.impact>=.90
                    route='joint' if host.n>1 else ('full' if risky else 'fold')
                    if host.n==1:
                        for side in ['fit','test']:save_window(f,p,d,side)
                    rec=dict(status='ready',route=route,noise_flag=noise,cal=int(sum(d['split']==0)),fit=int(sum(d['split']==1)),
                        test=int(sum(d['split']==2)),duplicates=int(d['duplicate_points']),**{j:float(v) for j,v in d.items() if j.startswith('cal_oot')})
                except ValueError as exc:rec=dict(status=str(exc),route='withhold')
                rows.append(dict(kic=host.kic,host=host.host,koi=p['koi'],**rec))
            dest=OUT/'config'/f'{host.kic}.json';dest.write_text(json.dumps(cfg,indent=2))
    pd.DataFrame(rows).to_csv(OUT/'blind_design.csv',index=False)

def fit(kic,mode):
    d=pd.read_csv(OUT/'blind_design.csv').query('kic==@kic')
    if not d.status.eq('ready').all():return
    seed=kic+sum(map(ord,mode))+617
    with blind_paths():
        m=population_model.HostModel(kic,mode)
        rng=np.random.default_rng(seed)
        pool,_=pilot(m,rng,seed)
        prefix=f'C_{kic}_{mode}'
        run(m,pool,prefix+'_fold',seed,cap=16000)
        if d.route.eq('full').any():
            with np.load(OUT/'chains'/(prefix+'_fold.npz')) as f:
                v=f['x'][:,::6].reshape(-1,m.dim)
            v=np.vstack([v,pool]);v=np.column_stack([v,rng.uniform(-7.99,-2.01,len(v))])
            run(EventTarget(kic,'full',mode=mode),v,prefix+'_full',seed+700003,cap=16000)

if __name__=='__main__':
    import sys
    if sys.argv[1]=='prepare':prepare()
    else:fit(int(sys.argv[1]),sys.argv[2])
