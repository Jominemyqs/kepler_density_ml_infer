import sys
import numpy as np
from population_model import HostModel
from population_data import OUT
from stageb_sampler import run

def main(kic,replicate=False):
    model=HostModel(kic,'source')
    pools=[]
    for directory in ('chains','refined'):
        with np.load(OUT/directory/f'{kic}_source.npz') as f:
            x=f['x'][:,::8];pools.append(x.reshape(-1,model.dim))
    # Lift independent circular fits over both eccentricity components to seed other chords.
    rng=np.random.default_rng(kic)
    with np.load(OUT/'refined'/f'{kic}_circular.npz') as f:
        x=f['x'][:,::20].reshape(-1,9)
    y=np.column_stack([x[:,:6],rng.normal(0,.45,(len(x),2)),x[:,6:9],rng.normal(0,.45,(len(x),2))])
    pools.append(y)
    if replicate:
        from population_fit import pilot
        extra,_=pilot(model,np.random.default_rng(kic+982),kic+982)
        pools.append(extra)
    run(model,np.vstack(pools),f'multi_{kic}'+('_rep' if replicate else ''),kic+1807+int(replicate)*55001,cap=32000)
if __name__=='__main__':main(int(sys.argv[1]),'--replicate' in sys.argv)
