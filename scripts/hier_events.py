"""Exact Gaussian event and quarter random effects with a finite host-level hyperprior."""
import json
import sys
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from archive import ROOT
from hier_inputs import OUT,PREV,DEV
from prospective_fit import paths
from prospective_predict import Prediction
from prospective_score import quantile
from stageb_windows import EventTarget
from stageb_assess import take
from koi98_gp import GP

SCALES=(.002,.01,.05)
FRACTIONS=(0.,.5)
NOISE=((0.,5.),(.3,5.),(.3,20.),(.8,5.),(.8,20.))
PRIOR=np.repeat([1/3,1/6,1/6,1/6,1/6],6)/6
MIX={'M0':(np.array([4]),np.ones(1)),'M1':(np.arange(6),np.ones(6)/6),
     'M2':(np.arange(30),PRIOR)}
NQ=18

def quarters(target):
    p=target.host.planets[0]
    h=pd.read_csv(ROOT/'data/metadata/quarterly_metadata.csv')
    h=h[(h.star_id==target.host.cfg['kic'])&(h.targettype.str.strip()=='long cadence')]
    centers=p['NEA_T0_BKJD']+p['NEA_PERIOD']*target.win.data['epoch']
    groups=[]
    for t in centers:
        q=h.loc[(h.start_time<=t)&(h.end_time>=t),'quarter'].unique()
        if len(q)!=1:raise ValueError(f'no unique Kepler quarter at {t}: {q}')
        groups.append(q[0])
    return np.array(groups,int)


def reduce_events(g,ld,active,sd,q,scale,frac):
    B=active*np.array([.05,scale,scale,scale])
    M=np.eye(4)+g[:,1:5,1:5]*B[:,:,None]*B[:,None,:]
    rhs=np.stack([g[:,1:5,0]*B,g[:,1:5,5]*B],axis=-1)
    sol=np.linalg.solve(M,rhs)
    res=g[:,0,0]+ld+np.linalg.slogdet(M)[1]-(rhs[:,:,0]*sol[:,:,0]).sum(1)
    a=g[:,0,5]-(rhs[:,:,1]*sol[:,:,0]).sum(1)
    G=np.maximum(0,g[:,5,5]-(rhs[:,:,1]*sol[:,:,1]).sum(1))
    var=sd**2*(1-frac)
    den=1+var*G
    terms=(res+np.log(den)-var*a*a/den,a/den,G/den)
    return np.stack([np.bincount(q,weights=t,minlength=NQ) for t in terms])


def integrated(st,sd):
    # Leading dimensions index hyperparameters, then quadratic, cross, and precision by quarter.
    var=sd**2*np.tile(FRACTIONS,st.shape[-3]//2)[:,None]
    den=1+var*st[...,2,:]
    return -.5*(st[...,0,:]+np.log(den)-var*st[...,1,:]**2/den).sum(-1)


class Block:
    def __init__(self,target,mask=None):
        w=target.win
        self.target=target;self.q=quarters(target)
        self.gp=GP('custom',points=mask,target=SimpleNamespace(model=w))
        self.n=len(self.gp.event)

    def stats(self,grid,sd,formal_ppm):
        out=[]
        for amp,tau in NOISE:
            g,ld=self.gp.moments(grid,amp*formal_ppm,tau,1)
            ld+=np.bincount(self.gp.event,minlength=len(ld))*np.log(2*np.pi)
            # Solve the four polynomial coefficients once per scenario scale.
            for scale in SCALES:
                for f in FRACTIONS:
                    out.append(reduce_events(g,ld,self.target.win.active,sd,self.q,scale,f))
        return np.stack(out)


def identify(host):
    source=PREV if host in DEV else OUT
    design=pd.read_csv(source/'design.csv')
    row=design[design.host==host].iloc[0]
    k=int(row.kic);tag=f'{k}_source'
    if (source/'chains'/(tag+'_repeat.json')).exists():tag+='_repeat'
    return source,row,k,tag


def calc(host,proposal=None):
    source,row,k,tag=identify(host)
    chain_dir=OUT if proposal else source
    tag=proposal or tag
    label=proposal or host
    info=json.loads((chain_dir/'chains'/(tag+'.json')).read_text())
    x,p,_=take(chain_dir/'chains'/(tag+'.npz'),128)
    with paths(source):
        fit=EventTarget(k,'full');fine=EventTarget(k,'full',fine=True)
        test=EventTarget(k,'full','test')
    design=Prediction(test)
    covered=design.covered & (np.bincount(test.win.event[design.inner],minlength=test.win.n)>0)
    oot=design.oot & covered[test.win.event]
    masks=[None,design.inner,oot|design.inner,oot]
    if not design.inner.any():raise ValueError('no supported inner data')
    blocks=[Block(fit),Block(fine)]+[Block(test,m) for m in masks]
    formal=np.median(fit.win.data['FLUX_ERR'])*1e6
    result=[]
    for v in x:
        val,phy,_=fit.decode(v);sd=phy[-1]
        grids=[m.win.grid(val[0],phy[3]) for m in (fit,fine,test)]
        st=[b.stats(grids[min(j,2)],sd,formal) for j,b in enumerate(blocks)]
        F=integrated(st[0],sd);FF=integrated(st[1],sd)
        pred=[integrated(st[0]+s,sd)-F for s in st[2:]]
        result.append([F,FF,pred[0],pred[1],pred[2]-pred[3]])
    np.savez_compressed(OUT/f'bridge_{label}.npz',log=np.array(result),physical=p,x=x)
    (OUT/f'info_{label}.json').write_text(json.dumps(dict(host=host,kic=k,chain=tag,rhat=info['rhat'],ess=info['ess'],
        base_ok=info['passed'],formal_ppm=formal,supported=int(covered.sum()),held=test.win.n,
        fit_quarters=np.unique(blocks[0].q).tolist(),held_quarters=np.unique(blocks[2].q).tolist(),
        noise_ok=bool(.8<=row.oot_sd<=1.2 and abs(row.lag)<=.1)),indent=2))


def analyze(host,proposal=None,only=None,reference=4):
    label=proposal or host
    data=np.load(OUT/f'bridge_{label}.npz')
    L=data['log'];p=data['physical'];n=len(p)
    info=json.loads((OUT/f'info_{label}.json').read_text());rows=[];weights={}
    for model,(ix,pi) in MIX.items():
        if only and model!=only:continue
        joint=L[:,0,ix]-L[:,0,reference,None]+np.log(pi)
        w=np.exp(joint-logsumexp(joint))
        weights[model]=w
        wx=w.sum(1);wh=w.sum(0)
        ess=1/(wx@wx);cm=wx.reshape(4,-1).sum(1)
        fine=logsumexp(L[:,1,ix]+np.log(pi),axis=1)-logsumexp(L[:,0,ix]+np.log(pi),axis=1)
        fine_w=wx*np.exp(fine-fine.max());fine_w/=fine_w.sum()
        ef=(wx@np.exp(fine-fine.max()))**2/(wx@np.exp(2*(fine-fine.max())))
        q=quantile(p[:,0],wx);qfine=quantile(p[:,0],fine_w)
        shift=(qfine[2]-q[2])/((q[3]-q[1])/2)
        valid=bool(info['base_ok'] and ess>=max(.2*n,100) and cm.min()>=.1 and cm.max()<=.45 and ef>=.5 and abs(shift)<=.25)
        r=dict(**info,model=model,weight_ess=ess,chain_min=cm.min(),chain_max=cm.max(),fine_overlap=ef,
               fine_shift=shift,valid=valid,method=proposal or 'archive bridge')
        if valid:
            r.update(zip(['rho025','rho16','rho50','rho84','rho975'],q))
        for name,j in [('whole',2),('inner',3),('conditional',4)]:
            pred=L[:,j,ix]
            r[name]=logsumexp(joint+pred)-logsumexp(joint)
            jj=joint.reshape(4,-1,len(ix))
            chain=logsumexp(jj+pred.reshape(jj.shape),axis=(1,2))-logsumexp(jj,axis=(1,2))
            r[name+'_mcse']=np.std(chain,ddof=1)/2
        r.update(prob_quarter=wh@(ix%2),prob_small_scale=wh@((ix%6)//2==0),
                 prob_ou=wh@(ix>=6))
        rows.append(r)
    np.savez_compressed(OUT/f'weights_{label}.npz',**weights)
    pd.DataFrame(rows).to_csv(OUT/f'models_{label}.csv',index=False)

if __name__=='__main__':
    host=int(sys.argv[1]);calc(host);analyze(host)

