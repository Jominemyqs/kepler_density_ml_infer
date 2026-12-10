"""Post-audit quarter-dependent third-light sensitivity on the fixed historical M1 model."""
import json
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from koi850_fit import OUT,SOURCE,PhysicalTarget
from koi850_evidence import OUT as META
from hier_events import quarters,reduce_events,integrated,SCALES,FRACTIONS,quantile
from prospective_fit import paths
from prospective_predict import Prediction
from hier_external import scores
import stageb_sampler
from stageb_assess import take

class WhiteBlock:
    def __init__(self,fit,mask,fractions):
        w=fit.win
        mask=np.ones(len(w.y),bool) if mask is None else mask
        self.q=quarters(fit);self.e=w.event[mask];self.active=w.active
        self.f=fractions[self.q[self.e]]
        self.i=w.index[mask];self.alpha=w.alpha[mask]
        self.U=w.u[mask,None]**np.arange(4)
        self.weight=w.w[mask];self.y=w.y[mask]
        self.ld=np.bincount(self.e,weights=np.log(2*np.pi/self.weight),minlength=len(self.q))

    def gram(self,grid,unit=False):
        d=grid[self.i]*(1-self.alpha)+grid[self.i+1]*self.alpha
        if not unit:d=d*self.f
        A=np.column_stack([self.y-d,(1+d[:,None])*self.U,d])
        n=len(self.q);gram=np.empty((n,6,6))
        for i in range(6):
            for j in range(i,6):
                col=np.bincount(self.e,weights=A[:,i]*A[:,j]*self.weight,minlength=n)
                gram[:,i,j]=col;gram[:,j,i]=col
        return gram

    def stats(self,grid,sd,unit=False):
        gram=self.gram(grid,unit)
        return np.array([reduce_events(gram,self.ld,self.active,sd,self.q,s,f) for s in SCALES for f in FRACTIONS])

def set_quarter_fractions(fit,fractions):
    """M0 proposal with the exact quarter multiplier inserted after exposure integration."""
    win=fit.win
    old_terms=win.terms
    ii=win.index.copy();alpha=win.alpha.copy()
    f=fractions[quarters(fit)[win.event]]
    win.index=np.arange(len(ii),dtype=np.int32)
    win.alpha=np.zeros(len(ii))
    def terms(grid):
        pred=f*(grid[ii]*(1-alpha)+grid[ii+1]*alpha)
        return old_terms(np.r_[pred,0.])
    win.terms=terms
    return f

def field_proposal(fit,fractions):
    f=set_quarter_fractions(fit,fractions)
    z=np.load(SOURCE/'chains/6291653_source.npz')['x']
    pool=z[:,::2].reshape(-1,fit.dim).copy()
    pool[:,4]-=.5*np.log(np.mean(f))
    with paths(OUT):stageb_sampler.run(fit,pool,'field_proxy',850772,cap=32000)
    info=json.loads((OUT/'chains/field_proxy.json').read_text())
    if not info['passed']:raise RuntimeError('unconverged field proposal')
    return take(OUT/'chains/field_proxy.npz',128)[:2]

def run():
    u=pd.read_csv(META/'ukirt_apertures.csv')
    a=u[np.isclose(u.sep_arcsec,4.637)].merge(pd.read_csv(META/'fits_quarters.csv'),on='quarter')
    ratio=10**(-.4*a.catalog_estimated_delta_Kp)
    a['target_fraction_proxy']=1/(1+ratio*a.inside/a.flfrcsap)
    a[['quarter','inside','flfrcsap','target_fraction_proxy']].to_csv(OUT/'field_proxy.csv',index=False)
    fractions=np.ones(18);fractions[a.quarter]=a.target_fraction_proxy
    with paths(SOURCE):
        fit,fine,test=[PhysicalTarget(6291653,'full',side,fine=flag,scenario='source') for side,flag in [('fit',False),('fit',True),('test',False)]]
    pred=Prediction(test)
    covered=pred.covered & (np.bincount(test.win.event[pred.inner],minlength=test.win.n)>0)
    oot=pred.oot&covered[test.win.event]
    blocks=[WhiteBlock(target,mask,fractions) for target,mask in [(fit,None),(fine,None),(test,None),(test,pred.inner),(test,oot|pred.inner),(test,oot)]]
    z=np.load(SOURCE/'bridge_850.npz');orig=z['log'];logs=[];errs=[]
    with paths(SOURCE):proposal=PhysicalTarget(6291653,'full',scenario='source')
    xfield,p=field_proposal(proposal,fractions)
    for i,x in enumerate(xfield):
        v,phy,_=fit.decode(x);sd=phy[-1]
        grids=[f.win.grid(v[0],1.) for f in (fit,fine,test)]
        def calc(unit):
            st=[b.stats(grids[min(j,2)],sd,unit) for j,b in enumerate(blocks)]
            F=integrated(st[0],sd);fineF=integrated(st[1],sd)
            rest=[integrated(st[0]+s,sd)-F for s in st[2:]]
            return np.stack([F,fineF,rest[0],rest[1],rest[2]-rest[3]])
        logs.append(calc(False))
        if i%32==0:
            v,phy,_=fit.decode(z['x'][i]);sd=phy[-1]
            grids=[f.win.grid(v[0],1.) for f in (fit,fine,test)]
            errs.append(abs(calc(True)-orig[i,:,:6]).max())
    assert max(errs)<1e-4,max(errs)
    L=np.array(logs);joint=L[:,0]-L[:,0,4,None]-np.log(6)
    w=np.exp(joint-logsumexp(joint));wx=w.sum(1)
    def score(j):return logsumexp(joint+L[:,j])-logsumexp(joint)
    fine=logsumexp(L[:,1],axis=1)-logsumexp(L[:,0],axis=1)
    wf=wx*np.exp(fine-fine.max());wf/=wf.sum()
    assert 1/(wx@wx)>102 and min(wx.reshape(4,-1).sum(1))>.1
    details=dict(rho=quantile(p[:,0],wx).tolist(),rho_fine=quantile(p[:,0],wf).tolist(),
        ess=1/(wx@wx),chain_mass=wx.reshape(4,-1).sum(1).tolist(),conditional=score(4),whole=score(2),
        inner=score(3),max_unit_control_error=max(errs))
    from hier_predict import Check
    check=Check(fit,test)
    check.fit.gp.moments=lambda grid,amp,tau,scale:(blocks[0].gram(grid),blocks[0].ld)
    original=check.pp.fields
    ftest=fractions[check.q[test.win.event]]
    def fields(x):
        d,B,sd=original(x)
        return d*ftest,B*((1+d*ftest)/(1+d))[:,None],sd
    check.pp.fields=fields
    rng=np.random.default_rng(3141)
    selected=np.searchsorted(w.ravel().cumsum(),(np.arange(96)+rng.random(96))/96)
    tails=[check.run(xfield[i],j) for i,j in zip(*np.unravel_index(selected,w.shape))]
    details['flat']=sum(t is not None for t in tails)
    details['conditional_upper_tails']=np.mean([t for t in tails if t is not None],axis=0).tolist()
    lw=np.log(w)
    chain_sc=logsumexp((lw+L[:,4]).reshape(4,-1),axis=1)-logsumexp(lw.reshape(4,-1),axis=1)
    details['conditional_mcse']=np.std(chain_sc,ddof=1)/2
    details['rho50_mcse']=np.std([quantile(pp,ww/ww.sum())[2] for pp,ww in zip(p[:,0].reshape(4,-1),wx.reshape(4,-1))],ddof=1)/2
    np.savez_compressed(OUT/'field_proxy_posterior.npz',physical=p,weight=w,log=L)
    (OUT/'field_proxy_result.json').write_text(json.dumps(details,indent=2))
    from hier_external import OLD
    g=pd.read_csv(OLD/'gaia_screen.csv').query('kic==6291653').iloc[0]
    lp,crps,pit=scores(p[:,0],wx,g.rho_dr3_kg_m3,1408*(g.iso_rho_err1-g.iso_rho_err2)/2)
    (OUT/'field_proxy_external.json').write_text(json.dumps(dict(log_density=lp,crps=crps,percentile=100*pit),indent=2))
if __name__=='__main__':run()
