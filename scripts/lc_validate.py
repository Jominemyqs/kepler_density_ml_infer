"""New-host full-window runs with the frozen Stage B measurement and exposure model."""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
from unittest.mock import patch
import numpy as np
import pandas as pd
import prospective_fit as original
import prospective_refit as refit
import prospective_score as score
from lc_design import OUT,candidates
from stageb_windows import EventTarget


class Pooled(EventTarget):
    """Shrink event slopes toward a common zero mean and pool curvature completely."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.win.active=self.win.active*np.array([1.,.002/.05,0.,0.])
        # full-window likelihood and conditional predictor both use this scaled design.


@contextmanager
def environment(model=EventTarget):
    def selection():
        return candidates().assign(selected=lambda d:d.chosen)
    sandbox=partial(original.paths,OUT)
    with patch.multiple(original,OUT=OUT,paths=sandbox,selection=selection,EventTarget=model), \
         patch.multiple(refit,OUT=OUT,paths=sandbox,EventTarget=model), \
         patch.multiple(score,OUT=OUT,paths=sandbox,EventTarget=model),sandbox():
        yield


def fit(k,mode):
    with environment():
        original.fit(k,mode)
        refit.refit(k,mode)


def pool_fit(k):
    from stageb_sampler import run
    tag=f'{k}_source'
    if (OUT/'chains'/(tag+'_repeat.json')).exists():tag+='_repeat'
    with environment(Pooled):
        m=Pooled(k,'full')
        with np.load(OUT/'chains'/(tag+'.npz')) as f:
            init=f['x'][:,::2].reshape(-1,m.dim)
        new=f'{k}_pooled'
        run(m,init,new,k+382572,cap=8000)
        if not json.loads((OUT/'chains'/(new+'.json')).read_text())['passed']:
            with np.load(OUT/'chains'/(new+'.npz')) as f:
                init=np.vstack([init[::4],f['x'][:,::2].reshape(-1,m.dim)])
            run(m,init,new+'_repeat',k+382573,cap=16000)


def batch():
    d=pd.read_csv(OUT/'design.csv')
    def work(job):
        k,mode,lc=job
        with (OUT/f'{k}_{mode}.log').open('a') as log:
            modes=[mode,'pooled'] if mode=='source' and lc else [mode]
            for label in modes:
                result=subprocess.run([sys.executable,'-B',__file__,str(k),label],stdout=log,stderr=subprocess.STDOUT)
                if result.returncode:return (k,label,result.returncode)
        return (k,mode,0)
    jobs=[(r.kic,mode,r.cadence=='LC') for r in d.itertuples() if r.status=='ready' for mode in ('source','circular')]
    with ThreadPoolExecutor(max_workers=4) as ex:
        pd.DataFrame(ex.map(work,jobs),columns=['kic','mode','exitcode']).to_csv(OUT/'jobs.csv',index=False)


def assess():
    from population_data import OLD as extdir
    from stellar_scoring import external
    main=[];events=[]
    for r in pd.read_csv(OUT/'design.csv').itertuples():
        for mode in (['source','circular','pooled'] if r.cadence=='LC' else ['source','circular']):
            tag=f'{r.kic}_{mode}'
            if (OUT/'chains'/(tag+'_repeat.json')).exists():tag+='_repeat'
            if not (OUT/'chains'/(tag+'.json')).exists():
                main.append(dict(kic=r.kic,host=r.host,cadence=r.cadence,model=mode,computational=False,
                                 qualified=False,status=r.status if r.status!='ready' else 'sampling unavailable'))
                continue
            with environment(Pooled if mode=='pooled' else EventTarget):
                row,e,_=score.one(r.kic,'source' if mode=='pooled' else mode,tag,r)
            row.update(model=mode,status='evaluated');main.append(row)
            for z in e:z['model']=mode
            events.extend(e)
    pd.DataFrame(main).to_csv(OUT/'models.csv',index=False)
    pd.DataFrame(events).to_csv(OUT/'event_scores.csv',index=False)
    # Only now consult the external reference and its eligibility.
    a=pd.read_csv(original.PILOT/'target_audit.csv').set_index('kic')
    g=pd.read_csv(extdir/'gaia_screen.csv').set_index('kic')
    rows=[]
    for r in main:
        k=r['kic'];eligible=bool(a.loc[k,'dr3_eligible'] and a.loc[k,'dr3_density_available'])
        rec=dict(kic=k,host=r['host'],model=r['model'],eligible=eligible,qualified=r['qualified'],flags=g.loc[k,'gaia_cautions'])
        if eligible and r['computational']:
            with np.load(OUT/'chains'/(r['chain']+'.npz')) as f:
                rec.update(external(f['physical'][:,:,0],g.loc[k,'rho_dr3_kg_m3'],
                           1408*(g.loc[k,'iso_rho_err1']-g.loc[k,'iso_rho_err2'])/2,np.random.default_rng(k)))
        rows.append(rec)
    pd.DataFrame(rows).to_csv(OUT/'external.csv',index=False)

if __name__=='__main__':
    arg=sys.argv[1]
    if arg=='prepare':
        with environment():original.prepare()
    elif arg=='batch':batch()
    elif arg=='score':assess()
    elif sys.argv[2]=='pooled':pool_fit(int(arg))
    else:fit(int(arg),sys.argv[2])

