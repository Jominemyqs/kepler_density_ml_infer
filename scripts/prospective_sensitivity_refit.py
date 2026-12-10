"""Supplementary fit-only direct sampling where importance overlap failed."""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from prospective_fit import OUT, paths
from prospective_predict import Prediction, bin_sum
from prospective_score import quantile
from stageb_assess import integration, take
from stageb_windows import EventTarget
from stageb_sampler import run


class BaselineMean(EventTarget):
    """Diagnostic plug-in model. Constant OOT likelihood cancels for a flat OOT continuum."""
    def __init__(self,k,fine=False):
        super().__init__(k,'full',fine=fine)
        w=self.win
        design=Prediction(self)
        self.oot_idx=w.index[design.oot]
        self.oot_alpha=w.alpha[design.oot]
        rest=~design.oot
        e=self.e=w.event[rest]
        self.idx=w.index[rest]
        self.alpha=w.alpha[rest]
        self.w=w.w[rest]
        base=(design.base_design[rest]*design.beta[e]).sum(1)
        self.mult=1+base
        self.offset=w.y[rest]-base

    def logp(self,x):
        try:
            v,p,lp=self.decode(x)
            g=self.win.grid(v[0],p[3])
            if np.any(np.abs(g[self.oot_idx]*(1-self.oot_alpha)+g[self.oot_idx+1]*self.oot_alpha)>1e-10):
                return -np.inf
            d=g[self.idx]*(1-self.alpha)+g[self.idx+1]*self.alpha
            r=self.offset-self.mult*d
            wd=self.w*d
            var=p[-1]**2
            scale=1+var*bin_sum(self.e,wd*d,self.win.n)
            a=bin_sum(self.e,wd*r,self.win.n)
            return lp-.5*((self.w*r*r).sum()+(np.log(scale)-var*a*a/scale).sum())
        except (ValueError,OverflowError,FloatingPointError):return -np.inf


def alternate(k,scenario,fine=False):
    if scenario=='conditional_baseline_mean_only':
        return BaselineMean(k,fine)
    model=EventTarget(k,'full',fine=fine)
    w=model.win
    w.w/=1.1**2
    w.base/=1.1**2
    return model


def fit_one(k,scenario):
    with paths():
        primary=pd.read_csv(OUT/'host_models.csv')
        row=primary[(primary.kic==k)&(primary['mode']=='source')].iloc[0]
        tag=f'{k}_direct_{scenario}'
        with np.load(OUT/'chains'/(row.chain+'.npz')) as f:
            pool=f['x'][:,::3].reshape(-1,f['x'].shape[-1])
        model=alternate(k,scenario)
        original=EventTarget(k,'full')
        metric=Prediction(original)
        i=int(scenario=='conditional_baseline_mean_only')
        diff=[]
        for x in pool[np.linspace(0,len(pool)-1,6,dtype=int)]:
            ratio=metric.fit_sensitivity(x)
            assert ratio[2]
            diff.append(model.logp(x)-original.logp(x)-ratio[i])
        np.testing.assert_allclose(np.ptp(diff),0,atol=2e-5)
        run(model,pool,tag,k+295713+i,cap=16000)
        fine=alternate(k,scenario,True)
        prefix=OUT/'chains'/tag
        info=json.loads(prefix.with_suffix('.json').read_text())
        x,p,allp=take(prefix.with_suffix('.npz'),64)
        rel,shift=integration(np.array([fine.logp(v)-model.logp(v) for v in x]),p[:,0])
        passed=bool(info['passed'] and rel>=.5 and abs(shift)<=.25)
        rec=dict(host=int(row.host),kic=k,scenario=scenario,chain=prefix.with_suffix('.npz').name,rhat=info['rhat'],ess=info['ess'],
                 fine_ess=rel,fine_shift=shift,passed=passed,ratio_check_spread=np.ptp(diff))
        if passed:
            z=quantile(allp[:,:,0].ravel())
            rec.update(zip(['rho025','rho16','rho50','rho84','rho975'],z))
            rec.update(width_ratio=(z[3]-z[1])/(row.rho84-row.rho16),
                       shift_halfwidth=2*(z[2]-row.rho50)/(row.rho84-row.rho16))
        (OUT/'chains'/(tag+'_result.json')).write_text(json.dumps(rec,indent=2,default=float))


def main():
    # Every source-orbit sensitivity contrast with inadequate overlap. No holdout use.
    df=pd.read_csv(OUT/'fit_sensitivity.csv')
    tasks=df[(df['mode']=='source') & ~df.valid]
    def job(r):
        subprocess.run([sys.executable,'-B',__file__,str(r.kic),r.scenario],check=True)
        return json.loads((OUT/'chains'/f'{r.kic}_direct_{r.scenario}_result.json').read_text())
    with ThreadPoolExecutor(max_workers=3) as executor:
        rows=list(executor.map(job,tasks.itertuples()))
    pd.DataFrame(rows).to_csv(OUT/'direct_sensitivity.csv',index=False)

if __name__=='__main__':
    if len(sys.argv)>1:fit_one(int(sys.argv[1]),sys.argv[2])
    else:main()

