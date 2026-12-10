"""Diagnose coupling of the apparent-density fit, eclipse samples and physical bounds."""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from koi97_bench_compare import reference
from koi97_bench_neural import Neural,features
from koi97_bench_reference import observations
from koi97_expanded import orbit,physical_samples
from koi97_projection import OUT,Projection


def main():
    cases=json.loads((OUT/"cases.json").read_text())
    rows=[]
    fig,axes=plt.subplots(1,2,figsize=(9,3.6),layout="constrained")
    for rep in ("R0","R1"):
        s=Projection(rep)
        for label,case in cases.items():
            y=observations(s,case)
            emb=s.embed(y)
            ref=reference(rep,case)[0].reshape(-1,9)
            for method in ("MCMC","MDN","NSF"):
                v=ref if method=="MCMC" else np.load(OUT/f"{rep}_{method}_{case}.npz")["v"]
                p=physical_samples(s.row,v)
                fitted=v.copy()
                fitted[:,0]=emb[0][0]
                lr=orbit(s.row,fitted)[0]
                conflict=(lr<2.1)|(lr>3.4)
                on=np.any((v<=s.raw.lo)|(v>=s.raw.hi),axis=1)
                close=np.min(np.minimum(v-s.raw.lo,s.raw.hi-v)/(s.raw.hi-s.raw.lo),axis=1)<1e-8
                row=dict(rep=rep,case=label,method=method,n=len(v),fitted_logrho_app=emb[0][0],
                         fitted_q2=emb[0][4],incompatible_fraction=conflict.mean(),
                         exact_or_roundoff_box_edge=on.mean(),within_1e8_fractional_edge=close.mean(),
                         q2_gt_0999=np.mean(p[:,4]>.999),physical_rho_within_1pct_lower=np.mean(p[:,0]<1.01*10**2.1))
                for mask,key in [(conflict,"incompatible"),(~conflict,"compatible")]:
                    row["q2_median_"+key]=np.median(p[mask,4]) if mask.any() else np.nan
                if method!="MCMC":
                    m=Neural(s,method).model
                    f=(features(s,y,emb)-m.mu.numpy())/m.sigma.numpy()
                    row["base_channels_clipped"]=int((abs(f[:45])>8).sum())
                rows.append(row)
                if rep=="R1" and label=="density_edge":
                    for ax,j in zip(axes,(0,4)):
                        x=np.sort(p[:,j])
                        ax.plot(x,np.arange(1,len(x)+1)/len(x),label=method,lw=1.7)
    pd.DataFrame(rows).to_csv(OUT/"boundary_diagnostics.csv",index=False)
    for ax,x in zip(axes,["Stellar density (kg m⁻³)","Quadratic limb parameter q₂"]):
        ax.set(xlabel=x,ylabel="Posterior cumulative probability")
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_xlim(124,180)
    axes[0].legend(frameon=False)
    fig.suptitle("R1 at the lower physical-density boundary · test observation 345")
    (OUT/"figures").mkdir(exist_ok=True)
    fig.savefig(OUT/"figures/boundary_posteriors.png",dpi=175)
    plt.close(fig)


if __name__=="__main__":main()

