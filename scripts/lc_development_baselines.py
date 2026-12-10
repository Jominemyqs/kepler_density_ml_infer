"""Development-only prediction of each right OOT wing using the opposite wing."""
import json
import numpy as np
import pandas as pd
from scipy.stats import chi2
from lc_design import OUT,PREV
from lc_recovery import settings
from population_data import EXPOSURE,OUT as PILOT
from stageb_windows import release


def evaluate(y,s,X,left,right):
    Xo=X[left]/s[left,None];Xr=X[right]
    cov=np.linalg.inv(np.eye(X.shape[1])+Xo.T@Xo)
    mean=Xr@cov@(Xo.T@(y[left]/s[left]))
    C=np.diag(s[right]**2)+Xr@cov@Xr.T
    residual=y[right]-mean
    Q=residual@np.linalg.solve(C,residual)
    return -.5*(Q+np.linalg.slogdet(C)[1]+len(residual)*np.log(2*np.pi)),chi2.sf(Q,len(residual))


def run():
    rows=[]
    dev=pd.read_csv(PREV/'selection.csv')
    with release() as h:
        for host in [421,809,929]:
            k=int(dev.loc[dev.host==host,'kic'].item())
            p=json.loads((PILOT/'config'/f'{k}.json').read_text())['planets'][0]
            d=h[p['tag']].data
            seg=h['SEGMENTS'].data
            order={x['EPOCH']:int(x['POLY_ORDER']) for x in seg[(seg['KOI']==p['tag'])&seg['USED']]}
            with np.load(PILOT/'observations'/(p['koi']+'.npz')) as design:
                events=design['epoch'][design['split']==1]
            for ep in events:
                ok=(d['EPOCH']==ep)&(d['FLAG']==0)&(abs(d['DT'])<p['window'])
                t=d['DT'][ok].astype(float);s=d['FLUX_ERR'][ok].astype(float);y=d['FLUX'][ok].astype(float)-1
                bound=.75*p['NEA_DURATION_HR']/24+EXPOSURE['LC']/172800
                left=t<=-bound;right=t>=bound
                rec=dict(host=host,epoch=ep,left=sum(left),right=sum(right),order=order[ep])
                if left.any() and right.any():
                    X=(t[:,None]/p['release_width'])**np.arange(4)*(np.arange(4)<=order[ep])
                    for m in ['M0','M1']:
                        rec[m+'_logscore'],rec[m+'_upper_tail']=evaluate(y,s,X*settings(m),left,right)
                    rec['gain']=rec['M1_logscore']-rec['M0_logscore']
                rows.append(rec)
    pd.DataFrame(rows).to_csv(OUT/'development_oot.csv',index=False)
if __name__=='__main__':run()

