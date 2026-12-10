"""Matched physical posterior contours at 68 and 95 percent histogram mass."""
import json
import numpy as np
from scipy.ndimage import gaussian_filter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from stageb_sampler import OUT

def run():
    labels={0:'Stellar density (kg/m³)',1:'Quadratic q₁',2:'Quadratic q₂',4:'Impact parameter',7:'e sin ω'}
    fig,axes=plt.subplots(2,3,figsize=(10,6.4),layout='constrained')
    methods=[('E','full','Empirical, unbinned','C0'),('E','fold','Empirical, folded','C1'),
             ('A','full','Event effects, unbinned','C2'),('A','ensemble','Event effects, folded','C3')]
    shown=set()
    for ax,k,host in zip(axes,(5780885,10264660),(97,98)):
        for col,(i,j) in enumerate([(7,0),(4,0),(1,2)]):
            samples=[]
            for fam,rep,desc,color in methods:
                path=OUT/'chains'/f'{fam}_{k}_{rep}'
                if fam=='E' and rep=='fold' and k==10264660:
                    path=OUT/'chains'/f'E_{k}_delayed'
                meta=path.with_suffix('.json')
                if not meta.exists() or not json.loads(meta.read_text())['passed']:continue
                with np.load(path.with_suffix('.npz')) as f:
                    a=f['physical'][:,:, [i,j]].reshape(-1,2)
                samples.append((a,desc,color));shown.add(desc)
            lo=np.min([np.quantile(a,.001,axis=0) for a,_,_ in samples],axis=0)
            hi=np.max([np.quantile(a,.999,axis=0) for a,_,_ in samples],axis=0)
            edges=[np.linspace(l,h,65) for l,h in zip(lo,hi)]
            xx,yy=[.5*(e[1:]+e[:-1]) for e in edges]
            for a,desc,color in samples:
                counts=np.histogram2d(*a.T,bins=edges)[0]
                mass=gaussian_filter(counts,1.15);order=np.sort(mass.ravel())[::-1]
                cut=order[np.searchsorted(np.cumsum(order)/order.sum(),[.95,.68])]
                ax[col].contour(xx,yy,mass.T,levels=cut,colors=color,linestyles=[':','-'])
            ax[col].set(xlabel=labels[i],ylabel=labels[j],title=f'KOI-{host}')
    handles=[Line2D([],[],color=color,label=desc) for _,_,desc,color in methods if desc in shown]
    fig.legend(handles=handles,loc='outside lower center',ncols=2)
    fig.savefig(OUT/'joint_physics.png',dpi=165);plt.close(fig)
if __name__=='__main__':run()

