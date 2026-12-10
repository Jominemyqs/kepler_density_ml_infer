"""Check study accounting, scientific release gates and saved assets after scoring."""
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from stageb_sampler import OUT, PILOT


def run():
    root = OUT.parent.parent
    pool = pd.read_csv(OUT/'selection.csv')
    selected = pool[pool.status == 'blind validation']
    design = pd.read_csv(OUT/'blind_design.csv')
    hosts = pd.read_csv(OUT/'blind_hosts.csv')
    models = pd.read_csv(OUT/'blind_models.csv')
    assert len(pool) == pool.kic.nunique() == 58 and pool.n.sum() == 67
    assert set(selected.kic) == set(hosts.kic) == set(design.kic)
    assert hosts.kic.nunique() == len(hosts) == 7 and design.koi.nunique() == 8
    assert set(selected.kic).isdisjoint(pool.loc[pool.pilot, 'kic'])
    ready = design.groupby('kic').status.apply(lambda s: (s == 'ready').all())
    expected = {(r.kic, mode) for r in selected.itertuples() if ready[r.kic]
                for mode in ['source', 'circular'] + (['unit'] if pd.notna(r.image) else [])}
    assert expected == set(zip(models.kic, models['mode']))
    jobs = json.loads((OUT/'blind_jobs.json').read_text())
    assert expected == {(j['kic'], j['mode']) for j in jobs}
    primary = models[models['mode'] == 'source'].set_index('kic')
    for row in hosts.itertuples():
        if not ready[row.kic]:
            assert not row.released
            continue
        m = primary.loc[row.kic]
        assert row.released == m.release
        if m.status == 'evaluated':
            assert m.release == bool(m.chain_pass and m.numeric_pass and m.noise_pass and m.pp_pass)
        if row.released:
            a = np.array([row.q025, row.q16, row.median, row.q84, row.q975])
            assert np.isfinite(a).all() and (np.diff(a) > 0).all()
        else:
            assert pd.isna(getattr(row, 'median', np.nan))
    hashes = {}
    for entry in (OUT/'frozen_hashes.txt').read_text().splitlines():
        digest, name = entry.split(maxsplit=1)
        assert hashlib.sha256((root/name).read_bytes()).hexdigest() == digest
        hashes[name] = digest
    for name in ['compression.png','joint_physics.png','shared_geometry.png','blind_checks.png']:
        assert (OUT/name).read_bytes()[:8] == b'\x89PNG\r\n\x1a\n'
    for name in ['empirical_compression','compression','duration_validation']:
        assert len(pd.read_csv(OUT/(name+'.csv'))) >= 4
    checks = dict(hosts=58, kois=67, blind_hosts=len(hosts), blind_kois=len(design),
                  selected_models=len(expected), job_failures=[j for j in jobs if j['exitcode']],
                  released=hosts.loc[hosts.released,'kic'].tolist(), frozen=hashes,
                  archived_manifest_sha256=hashlib.sha256((PILOT/'inference_manifest.json').read_bytes()).hexdigest(),
                  python=platform.python_version(), platform=platform.platform(),
                  packages={n: version(n) for n in ['numpy','scipy','astropy','pandas','matplotlib','emcee','batman-package']})
    (OUT/'verification.json').write_text(json.dumps(checks,indent=2)+'\n')

if __name__ == '__main__':
    run()

