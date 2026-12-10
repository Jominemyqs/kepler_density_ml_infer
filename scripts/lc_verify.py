"""Verify saved denominators, time isolation, decision gating and files from this run."""
import hashlib
import json
import numpy as np
import pandas as pd
from lc_design import OUT,PREV


def run():
    m=pd.read_csv(OUT/'models.csv')
    d=pd.read_csv(OUT/'design.csv')
    sel=pd.read_csv(PREV/'selection.csv')
    unused=sel[(sel.status=='eligible unselected') & ~sel.selected]
    assert d.kic.is_unique and len(d)==3 and set(d.kic)<=set(unused.kic)
    assert set(m.kic)==set(d.kic)
    assert not m.duplicated(['kic','model']).any()
    assert len(m)==8
    assert not m.loc[~m.computational,'rho50'].notna().any()
    assert m.loc[m.qualified,['computational','support_ok','noise_ok','conditional_ok']].all().all()
    for r in d.itertuples():
        p=json.loads((OUT/'config'/f'{r.kic}.json').read_text())['planets'][0]
        prefix=OUT/'observations'/p['koi']
        if r.status!='ready':continue
        with np.load(str(prefix)+'_fit.npz') as a,np.load(str(prefix)+'_test.npz') as b:
            assert a['epoch'].max()<b['epoch'].min()
            assert len(np.intersect1d(a['row_index'],b['row_index']))==0
    for r in m.itertuples():
        if r.status=='evaluated':
            with np.load(OUT/'chains'/(r.chain+'.npz')) as f:
                assert f['physical'].shape[0]==4 and f['physical'].shape[2]==10
    sims=pd.read_csv(OUT/'synthetic.csv')
    assert len(sims)==1536 and not sims.duplicated(['host','generator','fitted','case']).any()
    assert len(pd.read_csv(OUT/'validation.csv'))==3
    files=['models.csv','validation.csv','external.csv','synthetic.csv','development_events.csv','fresh_events.csv','protocol.md']
    digests={name:hashlib.sha256((OUT/name).read_bytes()).hexdigest() for name in files}
    (OUT/'verification.json').write_text(json.dumps(dict(fresh_hosts=len(d),scenarios=len(m),
        verified_saved_chains=int((m.status=='evaluated').sum()),passed_computation=int(m.computational.sum()),
        passed_joint_gates=int(m.qualified.sum()),paired_synthetic_inferences=len(sims),sha256=digests),indent=2))

if __name__=='__main__':run()

