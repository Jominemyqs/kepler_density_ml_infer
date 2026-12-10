"""Describe all scheduled event blocks, including cases rejected before inference."""
import json
import numpy as np
import pandas as pd
from stageb_windows import release
from stageb_sampler import OUT,PILOT
from population_data import observed

def run():
    chosen=pd.read_csv(OUT/'selection.csv').query("status=='blind validation'")
    output=[]
    with release() as f:
        meta={r['KOI']:r for r in f['TARGETS'].data}
        for k in chosen.kic:
            cfg=json.loads((PILOT/'config'/f'{k}.json').read_text());ps=cfg['planets']
            curves=[observed(f,p['tag'],meta[p['tag']])[1] for p in ps]
            ct=np.unique(np.concatenate([p['NEA_T0_BKJD']+p['NEA_PERIOD']*np.unique(a[-1]) for p,a in zip(ps,curves)]))
            bounds=np.quantile(ct,[.2,.75]);dup=np.intersect1d(curves[0][0],curves[1][0]) if len(ps)==2 else []
            for p,c in zip(ps,curves):
                good=~np.isin(c[0],dup);ep,index=np.unique(c[-1][good],return_inverse=True)
                times=p['NEA_T0_BKJD']+p['NEA_PERIOD']*ep;code=np.searchsorted(bounds,times)
                for t in bounds:code[abs(times-t)<=p['release_width']]=-1
                for v,lab in [(-1,'embargo'),(0,'calibration'),(1,'fit'),(2,'test')]:
                    event=code==v;output.append(dict(host=cfg['host'],kic=k,koi=p['koi'],block=lab,
                        events=event.sum(),points=event[index].sum(),cut1_bkjd=bounds[0],cut2_bkjd=bounds[1]))
    pd.DataFrame(output).to_csv(OUT/'blind_blocks.csv',index=False)
if __name__=='__main__':run()
