"""Diagnose failed exploration without interpreting inadmissible chains as posteriors."""
import json
import numpy as np
import pandas as pd
from lc_design import OUT
from koi97_ablate import diagnostics


def run():
    rows=[];branches=[]
    for r in pd.read_csv(OUT/'design.csv').itertuples():
        for mode in (['source','circular','pooled'] if r.cadence=='LC' else ['source','circular']):
            tag=f'{r.kic}_{mode}'
            if (OUT/'chains'/(tag+'_repeat.json')).exists():tag+='_repeat'
            path=OUT/'chains'/(tag+'.npz')
            if not path.exists():continue
            with np.load(path) as f:x,p=f['x'],f['physical']
            valid=json.loads(path.with_suffix('.json').read_text())['passed']
            grazing=p[:,:,4]+p[:,:,5]>1
            cols={f'native_{j}':x[:,:,j] for j in range(x.shape[-1])}
            names=['density','q1','q2','primary_flux','b','radius_ratio','h','k','epoch_sec','depth_sd']
            cols.update({name:p[:,:,j] for j,name in enumerate(names)})
            cols['grazing']=grazing.astype(float)
            for name,z in cols.items():
                if np.ptp(z)<1e-12:continue
                R,E=diagnostics(z[:,:,None]); med=np.median(z,axis=1)
                rows.append(dict(host=r.host,model=mode,name=name,rhat=R[0],ess=E[0],chain_pass=valid,
                                 chain_median_min=med.min(),chain_median_max=med.max()))
            for j in range(len(x)):
                branches.append(dict(host=r.host,model=mode,chain=j,chain_pass=valid,
                    grazing_occupancy=grazing[j].mean(),grazing_transitions=np.sum(np.diff(grazing[j])),
                    b_median=np.median(p[j,:,4]),h_median=np.median(p[j,:,6]),k_median=np.median(p[j,:,7])))
    pd.DataFrame(rows).to_csv(OUT/'parameter_mixing.csv',index=False)
    pd.DataFrame(branches).to_csv(OUT/'chain_geometry.csv',index=False)
if __name__=='__main__':run()

