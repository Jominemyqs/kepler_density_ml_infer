"""Record inputs to immutable pilot results and detect stale cached likelihoods."""
import hashlib
import json
from importlib.metadata import version
import platform
from population_data import OUT,ROOT

def manifest():
    files=sorted((OUT/'config').glob('*.json'))+sorted((OUT/'observations').glob('*.npz'))
    files+=list((ROOT/'scripts'/name) for name in [
        'population_data.py','population_model.py','population_fit.py','koi97_models.py',
        'koi97_ablate.py','koi196_orbit.py','koi97_bench_refine.py','koi97_bench_transport.py','model.py'])
    files += [OUT/'protocol.md',ROOT/'results/koi196_orbit/rv_grid.npz']
    hashes={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    path=OUT/'inference_manifest.json'
    if path.exists():
        previous=json.loads(path.read_text())['sha256']
        if hashes!=previous:raise ValueError('cached inference inputs changed; use a fresh output directory')
    else:path.write_text(json.dumps(dict(sha256=hashes,platform=platform.platform(),python=platform.python_version(),
        packages={p:version(p) for p in ['numpy','scipy','astropy','batman-package','emcee','pandas','torch']}),indent=2))
if __name__=='__main__':manifest()
