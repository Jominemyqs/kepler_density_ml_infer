"""Sky field and quarter visibility of the 4.637-arcsecond UKIRT source."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from koi850_evidence import OUT as META
from koi850_fit import OUT
from koi850_scene import points

def plot():
    d=points();g=pd.read_csv(META/'gaia_cone.csv',dtype={'source_id':str})
    target=g[g.source_id=='2077424210192781440'].iloc[0]
    def offsets(frame):
        return (frame.ra-target.ra)*3600*np.cos(np.radians(target.dec)),(frame.dec-target.dec)*3600
    fig,ax=plt.subplots(1,2,figsize=(9,4),layout='constrained')
    x,y=offsets(d);ax[0].scatter(x,y,facecolors='none',edgecolors='#53759a',s=40,label='UKIRT')
    gx,gy=offsets(g);ax[0].scatter(gx,gy,marker='+',s=55,color='#b65424',label='Gaia DR3')
    ax[0].scatter(0,0,marker='*',s=100,color='black',label='KOI-850')
    ax[0].annotate('4.64″ source',(x[1],y[1]),(19,-3),arrowprops=dict(arrowstyle='-',color='.4'))
    ax[0].set(xlabel='East offset (arcsec)',ylabel='North offset (arcsec)',aspect='equal')
    ax[0].invert_xaxis();ax[0].legend(frameon=False,fontsize=8)
    q=pd.read_csv(OUT/'field_proxy.csv');idx=q.inside
    ax[1].plot(q.quarter,q.target_fraction_proxy,color='#708091',lw=.8)
    for ok,col,label in [(True,'#ad582c','Centroid inside'),(False,'#397490','Centroid outside')]:
        a=q[idx==ok];ax[1].scatter(a.quarter,a.target_fraction_proxy,s=28,color=col,label=label)
    ax[1].set(xlabel='Kepler quarter',ylabel='Assumed target flux fraction',ylim=(.977,1.004),xticks=[1,5,9,13,17],title='Single-source aperture sensitivity')
    ax[1].legend(frameon=False,fontsize=8)
    fig.savefig(OUT/'field_aperture.png',dpi=170);plt.close(fig)
if __name__=='__main__':plot()
