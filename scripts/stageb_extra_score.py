import json
import numpy as np
import pandas as pd
from scipy.stats import chi2
from stageb_sampler import OUT
from stageb_assess import integration,take,pred_score
from stageb_empirical import Empirical

def run():
    rows=[]
    for k in (5780885,10264660):
        methods=['fold','full']
        if (OUT/'chains'/f'E_{k}_delayed.json').exists():methods.insert(1,'delayed')
        for method in methods:
            rep='fold' if method=='delayed' else method
            tag=f'E_{k}_{method}';path=OUT/'chains'/tag
            info=json.loads(path.with_suffix('.json').read_text());x,sub,p=take(path.with_suffix('.npz'))
            a=Empirical(k,rep);fine=Empirical(k,rep,fine=True)
            lw=np.array([fine.logp(v)-a.logp(v) for v in x]);ef,sh=integration(lw,sub[:,0])
            row=dict(host=a.host.cfg['host'],rep=method,passed=info['passed'],rhat=info['rhat'],ess=info['ess'],seconds=info['seconds'],ef=ef,shift=sh)
            for name,j in [('rho',0),('q1',1),('q2',2),('b',4),('r',5),('h',6),('k',7)]:
                for lab,val in zip(['025','16','50','84','975'],np.quantile(p[:,:,j],[.025,.16,.5,.84,.975])):
                    row[name+lab]=val
                if j:row['corr_rho_'+name]=np.corrcoef(p[:,:,0].ravel(),p[:,:,j].ravel())[0,1]
            for side in ['full','fold']:
                t=Empirical(k,side,'test');vals=np.array([t.values(v) for v in x])
                row[side+'_score'],row[side+'_mcse']=pred_score(vals[:,0]);row[side+'_tail']=chi2.sf(vals[:,1],vals[:,2]).mean()
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/'empirical_compression.csv',index=False)
if __name__=='__main__':run()
