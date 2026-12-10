"""Target strict grazing alternatives on the full unbinned likelihood."""
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize,least_squares
from scipy.special import ndtri
from koi1_fit import Model,OUT

def run(label,model_factory=Model,output=OUT):
    model=model_factory(label)
    with np.load(output/f'mh_{label}_all.npz') as f:
        x=f['native'][:,::max(1,f['native'].shape[1]//80)].reshape(-1,len(model.ix))
    def score(z):
        s=model.score(z);return s[0]+s[1]
    baseline=max(score(z) for z in x[:100]);base=np.median(x,axis=0)
    rows=[]
    for radius,fraction in [(0.125,.015),(.17,.25),(.24,.70),(.125,0.)]:
        initial=base.copy();initial[1]=fraction;initial[2]=(np.log(radius)-model.center[2])/model.scale[2]
        def native(y):
            z=y.copy();r=np.exp(model.center[2]+model.scale[2]*y[2])
            b=1-r+2*r*y[1]
            z[1]=(ndtri(b/(1+r))-model.center[1])/model.scale[1]
            return z
        def objective(y):
            val=score(native(y))
            return baseline-val if np.isfinite(val) else 1e12
        bounds=[(None,None)]*len(initial);bounds[1]=(0,.999)
        bounds[2]=((np.log(.004)-model.center[2])/model.scale[2],(np.log(.95)-model.center[2])/model.scale[2])
        for col in (4,5):
            if col in model.ix:
                j=list(model.ix).index(col)
                bounds[j]=((1e-6-model.center[col])/model.scale[col],(.999999-model.center[col])/model.scale[col])
        bounds[-1]=((-7.999-model.center[9])/model.scale[9],(-2.001-model.center[9])/model.scale[9])
        if fraction==0:
            # Near-contact starting state fitted to the unconstrained reference shape.
            # Only a proposal initializer; the objective below uses all real cadences.
            v,p,_=model.decode(base)
            ref=model.m.grid(v,p[8])
            vary=[0,2,3,4,5]
            def shape(free):
                y=initial.copy();y[vary]=free
                try:
                    v,p,_=model.decode(native(y),False)
                    return 1.e6*(model.m.grid(v,p[8])-ref)
                except ValueError:return np.full_like(ref,1.e6)
            lo=np.array([bounds[i][0] if bounds[i][0] is not None else -np.inf for i in vary])
            hi=np.array([bounds[i][1] if bounds[i][1] is not None else np.inf for i in vary])
            fit=least_squares(shape,initial[vary],bounds=(lo,hi),x_scale='jac',max_nfev=160)
            initial[vary]=fit.x
        opt=minimize(objective,initial,method='L-BFGS-B',bounds=bounds,options={'maxiter':350,'maxls':40,'ftol':2e-12,'gtol':.005})
        z=native(opt.x);v,p,_=model.decode(z)
        rows.append(dict(scenario=label,start_r=radius,start_contact=fraction,final_b=p[1],final_r=p[2],
                         final_q1=p[3],final_q2=p[4],score_loss=objective(opt.x),success=opt.success,
                         message=str(opt.message),nfev=opt.nfev))
    pd.DataFrame(rows).to_csv(output/f'geometry_{label}.csv',index=False)
if __name__=='__main__':
    for label in sys.argv[1:]:run(label)

