"""Characterize the secondary mode and assess the published likelihood approximation."""
import numpy as np
import pandas as pd
from koi196_orbit import OUT,P,phase_shift,Factors
from koi98_scale import normalized,quantiles

def run():
    axis=np.linspace(-.65,.65,521);h,k=np.meshgrid(axis,axis,indexing='ij')
    ph=phase_shift(h,k);base=-(h*h+k*k)/.02
    rv=Factors('O3').spline(axis,axis);rows=[]
    for width,path in [(.22,'timing_narrow'),(.28,'timing'),(.35,'timing_wide')]:
        d=np.load(OUT/(path+'.npz'))
        for key in ['q1_2','q2_2','both_1','both_2']:
            c=d[key];ls=np.interp(ph,d['phase'],c,left=0,right=0)
            row=dict(width=width,extraction=key,peak_phase=.5+d['phase'][c.argmax()],
                peak_log_factor=c.max(),halfphase_log_factor=np.interp(0,d['phase'],c))
            for name,ext in [('timing',0),('timing_rv',rv)]:
                w=normalized(base+ls+ext)
                row[name+'_p_h_gt_025']=w[h>.25].sum()
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/'clock_alias.csv',index=False)
    rows=[]
    for lab in ['O3','O4pub','O2pub','O5']:
        p=np.load(OUT/f'mh_{lab}_all.npz')['physical'].reshape(-1,10)
        h,k=p[:,5],p[:,6];phase=phase_shift(h,k)+p[:,7]/(86400*P)
        visible=p[:,1]*(1+k)/(1-k)<1+p[:,2]
        width=np.where(phase+.001>=0,.004,.011)
        base=-.5*((phase+.001)/width)**2
        alternatives={'condition_on_occultation':np.where(visible,0.,-np.inf)} if lab in ('O3','O5') else {
          'equal_mass_per_side_clock_summary':-np.log(width),
          'clock_symmetric_sigma_0.0075':-.5*((phase+.001)/.0075)**2-base,
          'no_epoch_offset_in_clock':-.5*((phase_shift(h,k)+.001)/np.where(phase_shift(h,k)+.001>=0,.004,.011))**2-base}
        for tag,lw in alternatives.items():
            w=normalized(lw);q=quantiles(p[:,0],w)
            rows.append(dict(scenario=lab,modification=tag,ess_fraction=1/(len(w)*(w@w)),median=q[2],
                shift=q[2]-np.median(p[:,0]),lo68=q[1],hi68=q[3]))
    pd.DataFrame(rows).to_csv(OUT/'clock_approximation.csv',index=False)
    historical=np.load(OUT/'mh_O1_all.npz')['physical']
    h=historical[:,:,5];k=historical[:,:,6]
    def component(x,center,low,high):
        width=np.where(x>=center,high,low)
        return -.5*((x-center)/width)**2-np.log(width)
    lw=(component(h,-.008,.007,.007)+component(k,-.096,.116,.084)
        -component(h,.002,.011,.011)-component(k,-.217,.103,.109))
    w=normalized(lw.ravel());q=quantiles(historical[:,:,0].ravel(),w)
    med=[quantiles(c[:,0],normalized(l))[2] for c,l in zip(historical,lw)]
    pd.DataFrame([dict(median=q[2],lo68=q[1],hi68=q[3],lo95=q[0],hi95=q[4],ess_fraction=1/(len(w)*(w@w)),
                       chain_median_range=np.ptp(med))]).to_csv(OUT/'coughlin_pdc_sensitivity.csv',index=False)
if __name__=='__main__':run()

