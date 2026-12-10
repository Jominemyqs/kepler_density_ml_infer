"""Noise-only posterior integration on OOT samples with per-event polynomial effects."""
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from koi98_gp_fit import GP,OUT,Target,BOUNDS,noise_proposal

def run():
    rows=[]
    for group in ['all','omit1','omit2','omit3']:
        t=Target('98_'+group);m=t.model
        mask=t.mask[m.event] & (np.abs(m.data['DT'])>.75*m.fit.row['NEA_DURATION_HR']/24)
        gp=GP('98_'+group,mask,t);grid=np.zeros(len(m.t))
        for kernel in (1,2):
            center,cov=noise_proposal(gp,grid,0,kernel)
            a=np.linspace(-5,5,33);L=np.linalg.cholesky(cov)
            h=center+np.array(np.meshgrid(a,a)).reshape(2,-1).T@L.T
            lp=np.array([gp.logs(grid,0,*np.exp(x),kernel).sum() if np.all((x>=BOUNDS[:,0])&(x<=BOUNDS[:,1])) else -np.inf for x in h])
            w=np.exp(lp-logsumexp(lp));edge=np.zeros((33,33),bool);edge[[0,-1],:]=True;edge[:,[0,-1]]=True
            row=dict(train=group,kernel=kernel,points=sum(mask),events=len(gp.events),edge_mass=w[edge.ravel()].sum())
            for j,key in enumerate(('amp_ppm','tau_min')):
                ix=np.argsort(h[:,j]);q=np.interp([.025,.16,.5,.84,.975],np.cumsum(w[ix]),np.exp(h[ix,j]))
                row.update({key+s:v for s,v in zip(['025','16','50','84','975'],q)})
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/'oot_noise.csv',index=False)
if __name__=='__main__':run()

