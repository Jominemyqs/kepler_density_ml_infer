"""Development run on the two archived, fully marginalized anchor chains."""
import pandas as pd
import numpy as np
from stageb_windows import EventTarget
from stageb_assess import take
from prospective_fit import OLD,OUT
from prospective_predict import Prediction

def run():
    rows=[]
    for k,host in [(5780885,97),(10264660,98)]:
        target=EventTarget(k,'full',side='test')
        p=Prediction(target)
        xx,_,_=take(OLD/'chains'/f'A_{k}_full.npz',12)
        for i,x in enumerate(xx):
            stats,flat=p.inner_scores(x)
            for task,z in stats.items():
                rows.append(dict(host=host,draw=i,task=task,flat=flat,**{n:v for n,v in z.items() if n!='event_ll'}))
    pd.DataFrame(rows).to_csv(OUT/'development.csv',index=False)
if __name__=='__main__':run()

