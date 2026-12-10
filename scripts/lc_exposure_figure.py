"""Show the clock-only reference shape and actual exposure footprints of representative events."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from lc_design import OUT,PILOT,response,signal,axis
from population_data import EXPOSURE
from stageb_windows import release

def run():
    table=pd.read_csv(OUT/'fresh_events.csv')
    fig,axes=plt.subplots(3,1,figsize=(8.4,6.3),layout='constrained')
    with release() as h:
        for ax,host in zip(axes,[607,791,254]):
            v=table[table.host==host].copy()
            v['distance']=abs(v.n_eff-v.n_eff.median())
            row=v.sort_values(['distance','epoch']).iloc[0]
            p=json.loads((PILOT/'config'/f'{int(row.kic)}.json').read_text())['planets'][0]
            d=h[p['tag']].data
            use=(d['EPOCH']==row.epoch)&(d['FLAG']==0)&(abs(d['DT'])<p['window'])
            t=d['DT'][use];T=p['NEA_DURATION_HR']/24
            exp=EXPOSURE[p['cadence']]/86400
            shape=response(t,p)[0].mean(1)[:,0]
            grid=np.linspace(-1.25*T,1.25*T,901)
            r=p['NEA_ROR'];b=p['NEA_IMPACT'];P=p['NEA_PERIOD']
            instantaneous=signal(grid,P,axis(P,T,b,r),b,r)
            ax.axvspan(-.5,.5,color='#f6ede1')
            ax.plot(grid/T,100*instantaneous,color='.45',lw=1.0,label='Instantaneous reference')
            ax.hlines(100*shape,(t-exp/2)/T,(t+exp/2)/T,color='#174f74',lw=2.7,label='Integrated exposure')
            ax.scatter(t/T,100*shape,s=7,c='#174f74')
            ax.set(ylabel='Δ flux (%)',title=f'KOI-{host}.01   {p["cadence"]}   ·   epoch {int(row.epoch)}   ·   effective depth samples {row.n_eff:.1f}',xlim=(-1.28,1.28))
    axes[-1].set_xlabel('Time from predicted transit center / catalog duration')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncols=2)
    fig.savefig(OUT/'exposure_footprints.png',dpi=170)
    plt.close(fig)
if __name__=='__main__':run()

