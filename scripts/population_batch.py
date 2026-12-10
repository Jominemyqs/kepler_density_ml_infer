"""Execute frozen pilot jobs with bounded parallelism and preserve failures."""
import os
import sys
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from population_data import OUT

def run(job):
    kic,mode=job
    refine='--refine' in sys.argv
    directory=OUT/('refined' if refine else 'chains')
    directory.mkdir(exist_ok=True)
    tag=f'{kic}_{mode}'
    if (directory/(tag+'.json')).is_file() and (directory/(tag+'.npz')).is_file():
        return dict(kic=kic,mode=mode,returncode=0,cached=True)
    if refine and json.loads((OUT/'chains'/(tag+'.json')).read_text())['passed']:
        return dict(kic=kic,mode=mode,returncode=0,initial_pass=True)
    with (directory/f'{kic}_{mode}.log').open('a') as log:
        result=subprocess.run([sys.executable,'-B','scripts/population_fit.py',str(kic),mode]+(['--refine'] if refine else []),stdout=log,stderr=subprocess.STDOUT)
    return dict(kic=kic,mode=mode,returncode=result.returncode)

if __name__=='__main__':
    jobs=[]
    for p in sorted((OUT/'config').glob('*.json')):
        c=json.loads(p.read_text())
        if not c['pilot']:continue
        modes=['circular','source']+(['unit'] if c['rcf'] is not None else [])+(['historical'] if c['host']==196 else [])
        jobs.extend((c['kic'],m) for m in modes)
    with ThreadPoolExecutor(max_workers=int(os.environ.get('KEPLER_WORKERS',5))) as pool:
        records=list(pool.map(run,jobs))
    (OUT/('refine_jobs.json' if '--refine' in sys.argv else 'jobs.json')).write_text(json.dumps(records,indent=2))


    if any(r['returncode'] for r in records):
        raise SystemExit('one or more samplers failed; see job logs')
