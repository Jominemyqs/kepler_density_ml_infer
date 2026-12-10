"""One prespecified fit-only recovery for failed chains. Never read the evaluation block."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
import subprocess
import pandas as pd
import numpy as np
from prospective_fit import OUT,paths
from stageb_windows import EventTarget
from stageb_sampler import run

def refit(k,mode):
    tag=f'{k}_{mode}'
    info=json.loads((OUT/'chains'/(tag+'.json')).read_text())
    if info['passed']:return
    rng=np.random.default_rng(k+99371)
    with np.load(OUT/'chains'/(tag+'.npz')) as f:
        base=f['x'][:,::2].reshape(-1,f['x'].shape[-1])
    with np.load(OUT/'chains'/(tag+'_init.npz')) as f:
        aux=f['x'][:,::12].reshape(-1,f['x'].shape[-1])
    aux=np.column_stack([aux,rng.uniform(-7.99,-2.01,len(aux))])
    with paths():
        run(EventTarget(k,'full',mode=mode),np.vstack([base,aux]),tag+'_repeat',k+99371+sum(map(ord,mode)),cap=16000)

def batch():
    jobs=pd.read_csv(OUT/'jobs.csv')
    def launch(r):
        if r.exitcode:return dict(kic=r.kic,mode=r.mode,exitcode=r.exitcode)
        with (OUT/f'{r.kic}_{r.mode}.log').open('a') as log:
            code=subprocess.run([sys.executable,'-B',__file__,str(r.kic),r.mode],stdout=log,stderr=subprocess.STDOUT).returncode
        return dict(kic=r.kic,mode=r.mode,exitcode=code)
    with ThreadPoolExecutor(max_workers=4) as pool:
        pd.DataFrame(list(pool.map(launch,jobs.itertuples()))).to_csv(OUT/'repeat_jobs.csv',index=False)
if __name__=='__main__':
    if len(sys.argv)>1:refit(int(sys.argv[1]),sys.argv[2])
    else:batch()

