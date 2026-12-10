"""Score all orbital scenarios on the single independent reference after the fits."""
import json
import numpy as np
import pandas as pd
from prospective_fit import OLD,OUT
from stellar_scoring import external

def run():
    history=pd.read_csv(OLD/'blind_models.csv')
    history=history[(history.host==195)&history.release]
    new=pd.read_csv(OUT/'orbit195.csv')
    ref=pd.read_csv(OLD/'blind_external.csv').query('host==195').iloc[0]
    rows=[]
    for label in ['circular','source','weak','velocity','velocity_wide']:
        if label in ('source','circular'):
            rec=history[history['mode']==label].iloc[0];path=OLD/'chains'/f'C_11502867_{label}_fold.npz'
            score=rec.logscore;tail=rec.fold_tail;valid=rec.release
        else:
            rec=new[new.model==label].iloc[0];path=OUT/'chains'/f'orbit195_{label}.npz'
            score=rec.score;tail=rec['tail'];valid=rec.valid
        row=dict(scenario=label,valid=valid,logscore=score,tail=tail,rhat=rec.rhat,ess=rec.ess)
        if valid:
            with np.load(path) as f:p=f['physical']
            rho=p[:,:,0]
            row.update(zip(['rho025','rho16','rho50','rho84','rho975'],np.quantile(rho,[.025,.16,.5,.84,.975])))
            if label!='circular':
                row['corr_rho_k']=np.corrcoef(rho.ravel(),p[:,:,7].ravel())[0,1]
                row['p_e_above_0p30']=np.mean(np.hypot(p[:,:,6],p[:,:,7])>.30)
            row.update(external(rho,ref.reference,ref.sigma,np.random.default_rng(195)))
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/'orbit195_comparison.csv',index=False)
if __name__=='__main__':run()

