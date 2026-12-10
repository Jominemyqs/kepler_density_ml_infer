"""Exact full-window orbital comparisons for Kepler-41, conditional on its catalog period."""
import sys
import numpy as np
from scipy.special import ndtri
from koi1_fit import Model
from koi1_chains import fit
from koi98_window import Window
from stellar_mcmc import Fit
from koi196_orbit import CONFIG, OUT, Factors, phase_shift, P


class Kepler41(Model):
    def __init__(self, label, step=18):
        if label not in ('O0', 'O1', 'O2', 'O2pub', 'O3', 'O4', 'O4pub', 'O5'):
            raise ValueError(f'Unknown orbital scenario: {label}')
        self.label = label
        self.orbit = label[:2]
        self.published = label.endswith('pub')
        self.ecc = label != 'O0'
        self.linear = self.blend = False
        photometry = Fit(196, 'event_eclipse', data_dir=CONFIG)
        self.m = Window(196, data_path=OUT/'data_196.npz', step=step, fit=photometry)
        quarter = self.m.data['quarter']
        observed = np.unique(quarter)
        self.mask = quarter < observed[-int(np.ceil(len(observed)/3))]
        self.ix = np.array([0, 1, 2, 3, 4, 5] + ([6, 7] if self.ecc else []) + [9])

        # Coordinates for proposal tuning only. Prior densities are evaluated in Model.decode.
        self.center = np.array([np.log10(700)-1.5*np.log10(1.101**2-.70**2), ndtri(.70/1.101),
                                np.log(.101), 4., .33, .45, 0., 0., 0., -5.5])
        self.scale = np.array([.004, .025, .006, 4., .05, .13, 1., 1., 1., .6])
        if label != 'O1':
            for key in ('ECOSW', 'ESINW'):
                photometry.row[key] = 0.
                photometry.row[key+'_EUP'] = photometry.row[key+'_ELO'] = 1.
            self.scale[6:8] = [.025 if self.orbit in ('O2', 'O4') else .1, .1]

        self.rv = None
        # The published and raw clocks are alternative measurements of the same early epochs.
        factors = {'O2pub': 'O5', 'O4pub': 'O3'}.get(label, self.orbit)
        self.factor = Factors(factors)
        self.velocity_without_eclipse = Factors('O3') if label == 'O4' else None

    def decode(self, z, factors=True):
        values, physical, prior = super().decode(z, False)
        if not factors:
            return values, physical, prior
        h, k, epoch = physical[5:8]
        visible = physical[1]*(1+k)/(1-k) < 1+physical[2]
        if self.published:
            if not visible:
                raise ValueError('published timing conditions on an observed occultation')
            residual = phase_shift(h, k) + epoch/(86400*P) + .001
            width = .004 if residual >= 0 else .011
            prior += self.factor(h, k) - .5*(residual/width)**2
        elif self.orbit in ('O2', 'O4') and not visible:
            # The raw photometric factor is normalized to the zero-depth likelihood.
            if self.velocity_without_eclipse is not None:
                prior += self.velocity_without_eclipse(h, k)
        else:
            prior += self.factor(h, k)
        return values, physical, prior


if __name__ == '__main__':
    for split in ['train', 'all']:
        fit(sys.argv[1], split, output=OUT, model_factory=Kepler41)

