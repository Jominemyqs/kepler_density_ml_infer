"""Numerical and release invariants for the host-level population pilot."""
import unittest
import json
import numpy as np
import pandas as pd
from population_data import OUT,fold
from population_model import HostModel
from model import scaled_axis

class PopulationTests(unittest.TestCase):
    def test_manifest_and_splits(self):
        a=pd.read_csv(OUT/'target_audit.csv');d=pd.read_csv(OUT/'split.csv')
        assert len(a)==a.koi.nunique()==67 and a.kic.nunique()==58
        assert (a.groupby('kic').size()==2).sum()==9
        assert d.kic.nunique()==12 and set(d.status)=={'ready'}
        for r in d.itertuples(self):
            cfg=json.loads((OUT/'config'/f'{r.kic}.json').read_text())
            p=next(p for p in cfg['planets'] if p['koi']==r.koi)
            with np.load(OUT/'observations'/(r.koi+'.npz')) as o:
                times=p['NEA_T0_BKJD']+p['NEA_PERIOD']*o['epoch']
                assert max(times[o['split']==0])+p['release_width']<r.boundary1
                assert min(times[o['split']==1])-p['release_width']>r.boundary1
                assert max(times[o['split']==1])+p['release_width']<r.boundary2
                assert min(times[o['split']==2])-p['release_width']>r.boundary2
                for side in ['fit','test']:
                    assert np.linalg.eigvalsh(o[side+'_cov']).min()>0
                    for count in [6,12]:np.testing.assert_allclose(o[f'{side}_w{count}'].sum(1),1)
        assert d[d.kic==12252424].duplicates.tolist()==[183,183]

    def test_shared_star_and_chord(self):
        m=HostModel(11086270,'source');x=m.start.copy()
        x[[6,7,11,12]]=[.2,.4,.6,-.8]
        rows,p,lp=m.decode(x)
        for j,row in enumerate(rows):
            h,k=row[5:7];g=(1+k)/np.sqrt(1-h*h-k*k)
            np.testing.assert_allclose(10**row[0]/g**3,p[0])
            assert scaled_axis(np.log10(p[0]),m.planets[j]['NEA_PERIOD'])*(1-np.hypot(h,k))>1+row[2]
        assert len(rows)==2 and m.logp(x)<=lp and np.isfinite(m.logp(x))
        x[0]=15;assert np.isneginf(m.logp(x))

    def test_orbit_measures_and_exposure(self):
        m=HostModel(3935914,'source');p=m.planets[0];rng=np.random.default_rng(655)
        z=rng.normal(size=(20000,2));scale=p['ECC_PRIOR_PARAM']
        e=np.linalg.norm([m.orbit(p,x) for x in z],axis=1)
        np.testing.assert_allclose(np.mean(e),scale,rtol=.03)
        coarse=m.residual(m.start)[0];fine=HostModel(3935914,'source',fine=True)
        assert coarse.shape==fine.residual(m.start)[0].shape
        assert m.parts[0][0].model.supersample_factor==15 and fine.parts[0][0].model.supersample_factor==31

    def test_embargo_and_no_test_flux_in_training(self):
        ep=np.repeat(np.arange(50),48);dt=np.tile(np.linspace(-.112,.112,48),50)
        t=ep+dt;s=np.full(len(t),.001);flux=np.ones(len(t))+.001*np.cos(t*25)
        cfg=dict(NEA_T0_BKJD=0,NEA_PERIOD=1,window=.12,release_width=.13,cadence='LC')
        def make(y):return fold((t,dt,y,s,abs(dt)>.08,ep),cfg,[12.5,35.5],[])
        a=make(flux);b=make(flux+.01*(ep>36))
        for key in ['calibration_cov','fit_y','fit_cov','fit_t6','fit_w6','test_cov']:np.testing.assert_array_equal(a[key],b[key])
        assert max(b['test_y']-a['test_y'])>.005
