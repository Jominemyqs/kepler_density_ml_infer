"""Frozen host selection and fit-only sampling, reusing the Stage B physical likelihood."""
import argparse
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import pandas as pd
import population_model
import stageb_sampler
import stageb_windows
from population_data import OUT as PILOT, fold, observed
from population_fit import pilot
from stageb_windows import EventTarget,release,save_window

OLD=PILOT.parent/'population_final'
OUT=PILOT.parent/'prospective_uq'

@contextmanager
def paths(destination=OUT):
    modules=[stageb_windows,population_model,stageb_sampler]
    previous=[m.OUT for m in modules]
    try:
        for m in modules:m.OUT=destination
        yield
    finally:
        for m,p in zip(modules,previous):m.OUT=p

def selection():
    rows=pd.read_csv(OLD/'selection.csv')
    a=pd.read_csv(PILOT/'target_audit.csv',usecols=['kic','used_events','catalog_impact'])
    a=a.groupby('kic').used_events.min()
    rows['used_events']=rows.kic.map(a)
    eligible=rows[(rows.status=='eligible unselected') & (rows.n==1) & (rows.used_events>=60)]
    sc=eligible[(eligible.cadence=='SC') & (eligible.snr>=1000)].sort_values(['impact','kic'])
    lc=eligible[eligible.cadence=='LC']
    # Four prespecified slots spanning impact, cadence and orbital-information source.
    chosen=[sc.iloc[0],sc.iloc[-1]]
    for source in ['Shabram','WangFord']:
        candidates=lc[lc.source.str.startswith(source)].sort_values(['snr','kic'],ascending=[False,True])
        chosen.append(candidates.iloc[0])
    selected={int(r.kic) for r in chosen}
    assert len(selected)==4
    rows['selected']=rows.kic.isin(selected)
    return rows

def prepare():
    rows=selection()
    rows.to_csv(OUT/'selection.csv',index=False)
    records=[]
    with paths(),release() as f:
        meta={r['KOI']:r for r in f['TARGETS'].data}
        for r in rows[rows.selected].itertuples():
            cfg=json.loads((PILOT/'config'/f'{r.kic}.json').read_text())
            p=cfg['planets'][0]
            shutil.copyfile(PILOT/'config'/f'{r.kic}.json',OUT/'config'/f'{r.kic}.json')
            rec=dict(kic=r.kic,host=r.host,source=r.source,cadence=r.cadence,image=r.image,
                     impact=r.impact,snr=r.snr,radius_ratio=p['NEA_ROR'],crowd=r.crowd)
            _,c=observed(f,p['tag'],meta[p['tag']])
            tc=p['NEA_T0_BKJD']+p['NEA_PERIOD']*np.unique(c[-1])
            try:
                design=fold(c,p,np.quantile(tc,[.2,.75]),[])
                np.savez_compressed(OUT/'observations'/(p['koi']+'.npz'),**design)
                for side in ['fit','test']:save_window(f,p,design,side)
                rec.update(status='ready',cal=int(sum(design['split']==0)),fit=int(sum(design['split']==1)),
                           test=int(sum(design['split']==2)),oot_sd=design['cal_oot_sd'],lag=design['cal_oot_lag1'],
                           pairs=design['cal_oot_pairs'])
            except ValueError as exc:rec['status']=str(exc)
            records.append(rec)
    pd.DataFrame(records).to_csv(OUT/'design.csv',index=False)

def fit(k,mode):
    seed=k+147001+sum(map(ord,mode))
    with paths():
        rng=np.random.default_rng(seed)
        m=population_model.HostModel(k,mode)
        tag=f'{k}_{mode}'
        if (OUT/'chains'/(tag+'.json')).exists():return
        pool,_=pilot(m,rng,seed)
        stageb_sampler.run(m,pool,tag+'_init',seed,cap=3000)
        with np.load(OUT/'chains'/(tag+'_init.npz')) as f:
            pool=np.vstack([pool,f['x'][:,::4].reshape(-1,m.dim)])
        pool=np.column_stack([pool,rng.uniform(-7.99,-2.01,len(pool))])
        model=EventTarget(k,'full',mode=mode)
        stageb_sampler.run(model,pool,tag,seed+700003,cap=8000)

def run_all():
    design=pd.read_csv(OUT/'design.csv')
    jobs=[(r.kic,m) for r in design.itertuples() if r.status=='ready' for m in ('source','circular')]
    def job(args):
        k,m=args
        with (OUT/f'{k}_{m}.log').open('a') as log:
            code=subprocess.run([sys.executable,'-B',__file__,str(k),m],stdout=log,stderr=subprocess.STDOUT).returncode
        return dict(kic=k,mode=m,exitcode=code)
    with ThreadPoolExecutor(max_workers=4) as executor:
        pd.DataFrame(list(executor.map(job,jobs))).to_csv(OUT/'jobs.csv',index=False)
if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='batch':run_all()
    else:fit(int(sys.argv[1]),sys.argv[2])

