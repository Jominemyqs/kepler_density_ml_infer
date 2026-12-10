"""Break down conditional scores by held Kepler quarter at fixed training posterior."""
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from hier_events import (OUT,MIX,FRACTIONS,Block,identify,paths,EventTarget,Prediction)


def by_quarter(st,sd):
    var=sd**2*np.tile(FRACTIONS,st.shape[0]//2)[:,None]
    den=1+var*st[:,2]
    return -.5*(st[:,0]+np.log(den)-var*st[:,1]**2/den)


def run(host):
    src,_,k,_=identify(host)
    with paths(src):
        train=EventTarget(k,'full');test=EventTarget(k,'full','test')
    pp=Prediction(test)
    mask=np.bincount(test.win.event[pp.inner],minlength=test.win.n)>0
    oot=pp.oot &mask[test.win.event]
    fit=Block(train);union=Block(test,pp.inner|oot);outside=Block(test,oot)
    formal=np.median(train.win.data['FLUX_ERR'])*1e6
    joint=np.load(OUT/f'weights_{host}.npz')
    xs=np.load(OUT/f'bridge_{host}.npz')['x'];ls=[]
    for x in xs:
        v,phy,_=train.decode(x);sd=phy[-1]
        F=fit.stats(train.win.grid(v[0],phy[3]),sd,formal);grid=test.win.grid(v[0],phy[3])
        ls.append(by_quarter(F+union.stats(grid,sd,formal),sd)-by_quarter(F+outside.stats(grid,sd,formal),sd))
    l=np.stack(ls)
    # Quarter log likelihoods add at fixed parameters. This must reconstruct the
    # existing joint conditional likelihood before posterior mixture averaging.
    full=np.load(OUT/f'bridge_{host}.npz')['log'][:,4]
    np.testing.assert_allclose(l.sum(2),full,rtol=0,atol=1e-7)
    rows=[]
    for q in np.unique(union.q[mask]):
        for m,(ix,_) in MIX.items():
            w=joint[m]
            with np.errstate(divide='ignore'):a=np.log(w)+l[:,ix,q]
            rows.append(dict(host=host,quarter=q,model=m,events=sum(mask&(union.q==q)),
                conditional=logsumexp(a),effective_draws=1/np.sum(np.exp(logsumexp(a,axis=1)-logsumexp(a))**2)))
    d=pd.DataFrame(rows)
    for _,g in d.groupby('quarter'):
        d.loc[g.index,'delta_m0']=g.conditional-g.loc[g.model=='M0','conditional'].item()
        d.loc[g.index,'delta_m1']=g.conditional-g.loc[g.model=='M1','conditional'].item()
    d.to_csv(OUT/f'quarter_scores_{host}.csv',index=False)

if __name__=='__main__':
    import sys
    run(int(sys.argv[1]))

