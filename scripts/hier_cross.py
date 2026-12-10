"""Test the converged M1 physical proposal against M2 using already evaluated joint likelihoods."""
from hier_events import OUT,analyze
from hier_predict import run

def cross():
    source='7259_M1_h1_warm'
    dest='7259_M2_h1_cross'
    for pattern in ('bridge_{}.npz','info_{}.json'):
        a=OUT/pattern.format(source);b=OUT/pattern.format(dest)
        if not b.exists():b.symlink_to(a.name)
    analyze(7259,dest,'M2',1)
    run(7259,dest)

if __name__=='__main__':cross()

