"""Execute frozen blind jobs and retain failures in the validation denominator."""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from stageb_sampler import OUT

def job(pair):
    k,mode=pair
    path=OUT/f'C_{k}_{mode}.log'
    with path.open('a') as log:
        r=subprocess.run([sys.executable,'-B','scripts/stageb_blind.py',str(k),mode],stdout=log,stderr=subprocess.STDOUT)
    return dict(kic=k,mode=mode,exitcode=r.returncode)

def run():
    rows=pd.read_csv(OUT/'blind_design.csv')
    jobs=[]
    for k,g in rows.groupby('kic'):
        if not g.status.eq('ready').all():continue
        cfg=json.loads((OUT/'config'/f'{k}.json').read_text())
        jobs.extend((k,m) for m in ['source','circular']+(['unit'] if cfg['rcf'] is not None else []))
    with ThreadPoolExecutor(max_workers=int(os.getenv('KEPLER_WORKERS',4))) as pool:
        info=list(pool.map(job,jobs))
    (OUT/'blind_jobs.json').write_text(json.dumps(info,indent=2))
if __name__=='__main__':run()
