"""Uncompressed archive of hosted parameter uncertainty and conditioning strength."""
import numpy as np
import pandas as pd
from lc_design import OUT
from lc_validate import Pooled,environment
from prospective_predict import Prediction
from stageb_windows import EventTarget

def run():
    rows=[]
    for r in pd.read_csv(OUT/'models.csv').itertuples():
        if not r.computational:continue
        with np.load(OUT/'chains'/(r.chain+'.npz')) as f:p=f['physical'].reshape(-1,10)
        cls=Pooled if r.model=='pooled' else EventTarget
        with environment(cls):t=cls(r.kic,'full','test',mode=r.mode)
        pr=Prediction(t)
        cols={'rho':p[:,0],'b':p[:,4],'r':p[:,5],'h':p[:,6],'k':p[:,7],'depth_sd':p[:,9]}
        rec=dict(kic=r.kic,host=r.host,model=r.model,grazing=np.mean(p[:,4]+p[:,5]>1),
                 depth_log68_prior_ratio=np.diff(np.quantile(np.log(p[:,9]),[.16,.84])).item()/(.68*6))
        for name,a in cols.items():
            rec.update(zip([name+q for q in ['16','50','84']],np.quantile(a,[.16,.5,.84])))
            if name!='rho' and np.ptp(a)>0:rec['corr_rho_'+name]=np.corrcoef(p[:,0],a)[0,1]
        for j in range(4):
            used=(t.win.active[:,j]!=0)&pr.covered
            if used.any():
                rec['oot_to_prior_sd_degree'+str(j)]=np.median(np.sqrt(pr.cov[used,j,j]))
        rows.append(rec)
    pd.DataFrame(rows).to_csv(OUT/'physical_diagnostics.csv',index=False)

if __name__=='__main__':run()

