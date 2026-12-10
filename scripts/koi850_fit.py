"""Full-window KOI-850 physical contrasts on the frozen hierarchy data and time split."""
from functools import partial
import json
import sys
from unittest.mock import patch
import numpy as np
from scipy.special import betaln
import hier_events
import hier_predict
import stageb_sampler
from prospective_fit import paths
from stageb_windows import EventTarget

SOURCE = hier_events.OUT
OUT = SOURCE.parent/'koi850_audit'
KIC = 6291653
SCENARIOS = ('source','circular','weak','blend95','limb')
u1,u2 = .4341,.2434
Q_CENTER = np.array([(u1+u2)**2,u1/(2*(u1+u2))])

class PhysicalTarget(EventTarget):
    def __init__(self,*args,scenario,**kwargs):
        if scenario not in SCENARIOS:raise ValueError(scenario)
        self.scenario=scenario
        super().__init__(*args,mode=scenario if scenario in ('weak','circular') else 'source',**kwargs)

    def decode(self,x):
        v,p,lp=super().decode(x)
        if self.scenario=='blend95':p[3]=.95
        if self.scenario=='limb':
            q=p[1:3];a=12*Q_CENTER;b=12*(1-Q_CENTER)
            lp+=np.sum((a-1)*np.log(q)+(b-1)*np.log1p(-q)-betaln(a,b))
        return v,p,lp

def run(scenario):
    src,row,k,tag=hier_events.identify(850)
    factory=partial(PhysicalTarget,scenario=scenario)
    with paths(src):fit=factory(k,'full')
    with np.load(src/'chains'/(tag+'.npz')) as old:
        pool=old['x'][:,::2].reshape(-1,old['x'].shape[-1]).copy()
    if scenario=='circular':pool=np.delete(pool,[6,7],axis=1)
    if scenario=='blend95':pool[:,4]-=.5*np.log(.95)
    if scenario=='source':raise ValueError('use archived source result')
    seed=850211+SCENARIOS.index(scenario)
    with paths(OUT):
        stageb_sampler.run(fit,pool,scenario,seed,cap=16000)
        name=scenario
        if not json.loads((OUT/'chains'/(name+'.json')).read_text())['passed']:
            prev=np.load(OUT/'chains'/(name+'.npz'))['x']
            pool=np.vstack([pool[::3],prev[:,::3].reshape(-1,fit.dim)])
            name+='_repeat'
            stageb_sampler.run(fit,pool,name,seed+901,cap=32000)
    with patch.multiple(hier_events,OUT=OUT,EventTarget=factory,identify=lambda host:(src,row,k,tag)):
        hier_events.calc(850,name)
        hier_events.analyze(850,name)
    with patch.multiple(hier_predict,OUT=OUT,EventTarget=factory,identify=lambda host:(src,row,k,tag)):
        hier_predict.run(850,name)

if __name__=='__main__':run(sys.argv[1])
