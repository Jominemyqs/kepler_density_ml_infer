"""Supplementary synthetic transfer with correlated exposure-averaged-flux residuals."""
import json
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from lc_design import OUT,PREV,axis
from lc_recovery import simulate,design,posterior
from model import scaled_axis
from population_data import OUT as PILOT
from stageb_windows import release

def run():
    rows=[]
    with release() as hd:
        for host in [421,809,929]:
            k=int(pd.read_csv(PREV/'selection.csv').query('host==@host').kic.item())
            p=json.loads((PILOT/'config'/f'{k}.json').read_text())['planets'][0]
            events=design(hd,p);P=p['NEA_PERIOD']
            center=3*np.log10(axis(P,p['NEA_DURATION_HR']/24,.5,p['NEA_ROR'])/scaled_axis(0,P))
            truth,b,sd,ys=simulate(p,events,np.random.default_rng(20261208+host),center-.22,center+.22)
            rng=np.random.default_rng(8333607+host)
            noise=[];iid=[]
            for _,t,s,_ in events:
                C=np.exp(-abs(t[:,None]-t)/(30/1440))*np.median(s)**2
                z=rng.normal(size=(128,len(t)))
                noise.append(z@np.linalg.cholesky(C).T)
                iid.append(z*np.median(s))
            # Both fits face the *same* correlated realisation for the corresponding matched baseline.
            for name in ['M0','M1']:
                for label,nuisance in [('correlated',noise),('variance_matched_iid',iid)]:
                    y=[a+n for a,n in zip(ys[name],nuisance)]
                    q=posterior(p,events,y,center-.22,center+.22,181,24,name)
                    rho=10**truth
                    for i,z in enumerate(q):
                        rows.append(dict(perturbation=label,host=host,case=i,truth=rho[i],fitted=name,inside68=z[1]<=rho[i]<=z[3],
                                         inside95=z[0]<=rho[i]<=z[4],rho025=z[0],rho16=z[1],rho50=z[2],rho84=z[3],rho975=z[4]))
    df=pd.DataFrame(rows);df.to_csv(OUT/'red_noise_stress.csv',index=False)
    base=pd.read_csv(OUT/'synthetic.csv').query('generator==fitted')
    v=df.merge(base[['host','case','fitted','inside68','inside95']],on=['host','case','fitted'],validate='many_to_one',suffixes=('','_white'))
    ans=[]
    for (host,fit,label),d in v.groupby(['host','fitted','perturbation']):
        row=dict(host=host,model=fit,perturbation=label,cases=len(d))
        for n in ['68','95']:
            z=d['inside'+n]
            ci=binomtest(z.sum(),len(z)).proportion_ci(method='wilson')
            diff=z.astype(int)-d['inside'+n+'_white'].astype(int)
            row.update({f'coverage{n}':z.mean(),f'lower{n}':ci.low,f'upper{n}':ci.high,f'delta{n}':diff.mean()})
        ans.append(row)
    pd.DataFrame(ans).to_csv(OUT/'red_noise_summary.csv',index=False)

if __name__=='__main__':run()

