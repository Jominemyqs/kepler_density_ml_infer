"""Write paired, within-block prediction diagnostics in tidy form."""
import json
import numpy as np
import pandas as pd
from koi98_window import OUT

def summarize():
    diagnostics=json.loads((OUT/'block_predictions.json').read_text())
    events=pd.read_csv(OUT/'event_predictions.csv')
    rows=[]
    for j in range(1,4):
        tag=f'98_omit{j}'
        a,b=(next(r for r in diagnostics if r['tag']==m) for m in (tag,tag+'_zero'))
        new,old=(events[events['mode']==m].set_index('epoch') for m in (tag,tag+'_zero'))
        change=new.log_score-old.log_score
        rows.append(dict(held_quarters='-'.join(map(str,[a['quarters'][0],a['quarters'][-1]])),events=a['n_epochs'],
            points=a['n_points'],joint_log_score_gain=a['joint_log_score']-b['joint_log_score'],
            event_log_score_gain=change.sum(),events_gain=int((change>0).sum()),median_event_gain=change.median(),
            largest_event_gain=change.max(),largest_gain_epoch=int(change.idxmax()),
            free_chain_score_range=a['chain_log_score_spread'],zero_chain_score_range=b['chain_log_score_spread'],
            depth_p=a['depth_tail_probability'],zero_depth_p=b['depth_tail_probability'],quarter_mean_contrast_p=a['quarter_heterogeneity_p'],
            oot_lag=a['oot_lag1_obs'][1],rep_lag_lo=a['oot_lag1_rep'][0],rep_lag_hi=a['oot_lag1_rep'][2],
            rms=a['fold_rms_ppm'],rms_rep_lo=a['fold_rms_rep_ppm'][0],rms_rep_hi=a['fold_rms_rep_ppm'][2],
            rms_upper=a['fold_rms_upper'],free_converged=a['passed'],zero_converged=b['passed']))
    pd.DataFrame(rows).to_csv(OUT/'holdout_comparison.csv',index=False)

if __name__=='__main__':summarize()
