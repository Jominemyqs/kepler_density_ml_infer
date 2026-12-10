"""Summarize primary-orbit fit-only contrasts without publishing failed intervals."""
import pandas as pd
from prospective_fit import OUT

def run():
    direct=pd.read_csv(OUT/'direct_sensitivity.csv')
    original=pd.read_csv(OUT/'fit_sensitivity.csv')
    original=original[original['mode']=='source']
    rows=[]
    for r in original.itertuples():
        if r.valid:
            z=r
            method='importance'
            qualified=True
        else:
            z=direct[(direct.kic==r.kic)&(direct.scenario==r.scenario)].iloc[0]
            method='direct'
            qualified=bool(z.passed)
        row=dict(host=r.host,kic=r.kic,scenario=r.scenario,method=method,qualified=qualified,
                 rhat=z.rhat if method=='direct' else None,ess=z.ess)
        if qualified:
            for key in ['rho025','rho16','rho50','rho84','rho975','shift_halfwidth','width_ratio']:
                row[key]=getattr(z,key)
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/'source_sensitivity.csv',index=False)
if __name__=='__main__':run()

