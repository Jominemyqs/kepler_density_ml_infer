"""Independent white likelihood and block-score parity; report prior-overlap diagnostics."""
import json
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from koi98_gp_fit import imaging_logratio
from koi98_gp import OUT,GP,Target,jsonout
from koi98_window_validate import samples,logmean
from koi98_window import OUT as WHITE

def weights(data,logw):
    w=np.exp(logw-logsumexp(logw))
    result=[]
    for values in data.T:
        ix=np.argsort(values)
        result.append(np.interp([.025,.16,.5,.84,.975],np.cumsum(w[ix]),values[ix]).tolist())
    return result,float(1/(w@w))

def run():
    result=[]
    for b in range(1,4):
        tag=f'98_omit{b}';t=Target(tag);m=t.model
        gp=GP(tag,~t.mask[m.event],t);rng=np.random.default_rng(15683+sum(map(ord,tag)))
        # Re-evaluate on independent draws. Pointwise parity separately removes MC noise.
        logs=[];error=[]
        for ch in samples(tag)[1]:
            rows=[]
            for x in ch[rng.choice(len(ch),160,replace=False)]:
                v,p,_=t.decode(x);grid=m.grid(v,p[8]);l=gp.logs(grid,p[9],0.,8.,1)[gp.events]
                ref=(m.likelihood(m.terms(grid),p[9])-.5*m.norm)[gp.events]
                error.append(max(abs(l-ref)));rows.append(l.sum())
            logs.append(rows)
        new=logmean(np.array(logs).ravel());old=json.loads((WHITE/f'predictions_{tag}.json').read_text())
        result.append(dict(tag=tag,max_abs_event_log_error=max(error),replicated_score=new,
                    archived_score=old['joint_log_score'],replication_delta=new-old['joint_log_score']))
    pd.DataFrame(result).to_csv(OUT/'white_parity.csv',index=False)
    p=samples('98_all')[2];flat=p.reshape(-1,10);lw=np.array([imaging_logratio(v) for v in flat])
    qs,ess=weights(flat,lw);lw=lw.reshape(p.shape[:2])
    chain=[weights(pi,wi)[0][0][2] for pi,wi in zip(p,lw)]
    jsonout('white_imaging.json',dict(quantiles=qs,weight_ess=ess,draws=len(flat),chain_rho=chain,
        max_weight=float(np.exp(lw.max()-logsumexp(lw))),method='prior density ratio in f, approximate tails from archived N0'))
if __name__=='__main__':run()

