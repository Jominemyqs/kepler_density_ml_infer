"""Same-star photon-budget control: coadd real SC design rows within contiguous 30-exposure groups."""
import json
import numpy as np
import pandas as pd
from lc_design import OUT,response
from population_data import EXPOSURE,OUT as PILOT
from stageb_windows import release

def run():
    k=5780885
    p=json.loads((PILOT/'config'/f'{k}.json').read_text())['planets'][0]
    rows=[]
    with release() as hd:
        data=hd[p['tag']].data
        ok=(data['FLAG']==0)&(abs(data['DT'])<p['window'])
        for ep in np.unique(data['EPOCH'][ok]):
            mask=ok&(data['EPOCH']==ep)
            t=data['DT'][mask];s=data['FLUX_ERR'][mask]
            ix=np.argsort(t);t=t[ix];s=s[ix]
            j=response(t,p,sub=7)[0].mean(1)
            bounds=np.flatnonzero(np.diff(t)>1.5*EXPOSURE['SC']/86400)+1
            groups=[]
            for run in np.split(np.arange(len(t)),bounds):
                groups.extend(run[:len(run)//30*30].reshape(-1,30))
            if not groups:continue
            g=np.array(groups);w=s[g]**-2;W=w.sum(1)
            J=j[g];avg=(J*w[:,:,None]).sum(1)/W[:,None]
            raw=np.einsum('gnd,gn->d',J*J,w)
            merged=np.einsum('gd,g->d',avg*avg,W)
            efficiency=np.divide(merged,raw,out=np.full(3,np.nan),where=raw>0)
            rows.append(dict(host=97,epoch=ep,all_sc=len(t),paired_sc=g.size,coadds=len(g),
                             depth=efficiency[0],impact=efficiency[1],duration=efficiency[2]))
    pd.DataFrame(rows).to_csv(OUT/'same_star_coadds.csv',index=False)
if __name__=='__main__':run()

