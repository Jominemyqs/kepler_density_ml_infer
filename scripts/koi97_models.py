"""Likelihoods for the KOI-97 ablations. Time is in days except named offsets."""

import batman
import numpy as np
from koi97_events import FOLD, LD
from model import HIGH, LOW, scaled_axis
from scipy.optimize import least_squares

BASE = ["logrho_app", "b", "ror"]
EXTRA = {
    "A0": [],
    "A1": ["offset_sec"],
    "A2": ["offset_sec", "period_sec"],
    "B1": ["q1", "q2"],
    "B2": ["alpha_h", "alpha_r", "alpha_theta"],
    "combined_timed": ["q1", "q2", "z_h", "z_k", "offset_sec"],
    "C1": ["z_h", "z_k"],
    "combined": ["q1", "q2", "z_h", "z_k"],
}
START = {
    "offset_sec": 0.0,
    "period_sec": 0.0,
    "q1": sum(LD) ** 2,
    "q2": LD[0] / (2 * sum(LD)),
    "alpha_h": 0.35,
    "alpha_r": 0.5,
    "alpha_theta": 0.62,
    "z_h": 0.0,
    "z_k": 0.0,
}
LIMITS = {
    "offset_sec": (-300, 300),
    "period_sec": (-2, 2),
    "q1": (0, 1),
    "q2": (0, 1),
    "alpha_h": (0.000001, 1),
    "alpha_r": (0.000001, 1),
    "alpha_theta": (0, 1),
    "z_h": (-12, 12),
    "z_k": (-12, 12),
}


def sing(alpha_h, alpha_r, alpha_theta):
    """Kipping 2016 eq. 76 in the LDC3 forward convention."""
    h, r, angle = np.cbrt(alpha_h), np.sqrt(alpha_r), 2 * np.pi * alpha_theta
    transverse = 1.5 * r * np.cos(angle)
    radial = 4.500841772313891 + 0.25 * 17.14213562373095 * r * np.sin(angle)
    return h * np.array(
        [
            radial - transverse,
            -7.996825477806030 - 8.566161603278331 * r * np.sin(angle),
            radial + transverse,
        ]
    )


# Columns multiply H, H sqrt(alpha_r) cos(angle), H sqrt(alpha_r) sin(angle).
CONE_INV = np.linalg.inv(
    np.array(
        [
            [4.500841772313891, -1.5, 17.14213562373095 / 4],
            [-7.996825477806030, 0, -8.566161603278331],
            [4.500841772313891, 1.5, 17.14213562373095 / 4],
        ]
    )
)


def inverse_sing(c):
    height, x, y = CONE_INV @ c
    return np.array(
        [height**3, (x * x + y * y) / height**2, np.arctan2(y, x) / (2 * np.pi) % 1]
    )


def admissible(c):
    a, b, d = c
    derivative = [a, a + 1.5 * b + 2 * d]
    if d > 0 and 0 < -3 * b / (8 * d) < 1:
        derivative.append(a - 9 * b * b / (32 * d))
    return 0 < sum(c) < 1 and b < 0 and d >= -1 and min(derivative) >= 0


def physical(row, names, v):
    pars = dict(zip(names, v))
    h, k = [
        row[key] + pars[z] * abs(row[key + ("_EUP" if pars[z] >= 0 else "_ELO")])
        if z in pars
        else 0.0
        for key, z in (("ECOSW", "z_h"), ("ESINW", "z_k"))
    ]
    e = np.hypot(h, k)
    if not 0 <= e < 1:
        raise ValueError("invalid eccentricity")
    rho = v[0] - 3 * np.log10((1 + k) / np.sqrt(1 - e * e))
    u = LD
    if "q1" in pars:
        root = np.sqrt(pars["q1"])
        u = [2 * root * pars["q2"], root * (1 - 2 * pars["q2"])]
    if "alpha_h" in pars:
        c = sing(*v[3:6])
        if not admissible(c):
            raise ValueError("outside physical Sing profile")
        u = [0.0, *c]
    if "c2" in pars:
        c = v[3:6]
        alpha = inverse_sing(c)
        if not (0 < alpha[0] < 1 and 0 <= alpha[1] < 1 and admissible(c)):
            raise ValueError("outside Kipping cone or physical constraints")
        u = [0.0, *c]
    return rho, h, k, u


class Transit:
    def __init__(self, row, t, nonlinear=False, fac=0.012):
        self.row = row
        self.density_bounds = (LOW[0], HIGH[0])
        self.p = p = batman.TransitParams()
        p.t0 = 0.0
        p.per = row["NEA_PERIOD"]
        p.rp = 0.08
        p.a = 8.0
        p.inc = 86.0
        p.ecc = 0.0
        p.w = 90.0
        p.limb_dark = "nonlinear" if nonlinear else "quadratic"
        p.u = [0, 0.5, -0.2, 0.3] if nonlinear else LD
        self.model = batman.TransitModel(
            p,
            np.ascontiguousarray(t, dtype=float),
            supersample_factor=5,
            exp_time=58.8488 / 86400 * 0.8,
            fac=fac,
        )

    def evaluate(self, names, v):
        pars = dict(zip(names, v))
        logrho, h, k, u = physical(self.row, names, v)
        if not self.density_bounds[0] <= logrho <= self.density_bounds[1]:
            raise ValueError("physical log density outside prior")
        p = self.p
        p.per = self.row["NEA_PERIOD"] + pars.get("period_sec", 0) / 86400
        p.t0 = pars.get("offset_sec", 0) / 86400
        p.a = scaled_axis(logrho, p.per)
        p.ecc = np.hypot(h, k)
        if p.a * (1 - p.ecc) <= 1 + v[2]:
            raise ValueError("periastron intersects star")
        p.rp = v[2]
        p.inc = np.degrees(np.arccos(v[1] * (1 + k) / (p.a * (1 - p.ecc**2))))
        p.w = np.degrees(np.arctan2(k, h)) if p.ecc else 90.0
        p.u = list(u)
        return self.model.light_curve(p)


class Fold:
    def __init__(self, obs, mode, design=None, fac=0.012):
        self.obs = obs
        self.mode = mode
        design = np.load(FOLD) if design is None else design
        self.grid = design["grid"]
        self.w = design["weights"]
        self.y = design["flux"]
        self.s = design["error"]
        self.transit = Transit(obs.row, self.grid.ravel(), mode == "B2", fac)
        self.names = BASE + EXTRA[mode]
        self.start = np.array([2.4, 0.51, 0.0814] + [START[k] for k in EXTRA[mode]])
        # In eccentric runs the box truncation applies to physical log density.
        bounds = list(zip(LOW, HIGH)) + [LIMITS[k] for k in EXTRA[mode]]
        if "z_k" in self.names:
            bounds[0] = (1.4, 4.1)
        self.lo, self.hi = np.array(bounds).T

    def predict(self, v):
        return (
            self.w * self.transit.evaluate(self.names, v).reshape(self.grid.shape)
        ).sum(1)

    def data_res(self, v):
        return (self.y - self.predict(v)) / self.s

    def residual(self, v):
        nuisance = [v[i] for i, k in enumerate(self.names) if k.startswith("z_")]
        try:
            return np.r_[self.data_res(v), nuisance]
        except ValueError:
            return np.full(len(self.y) + len(nuisance), 1e8)

    def fit(self, start=None):
        return least_squares(
            self.residual,
            self.start if start is None else start,
            bounds=(self.lo + 1e-9, self.hi - 1e-9),
            x_scale="jac",
            diff_step=2e-5,
            ftol=1e-10,
            xtol=1e-11,
            max_nfev=600,
        )


def profile(t, flux, err, model, order, width):
    """Whitened QR/SVD least squares on all retained points of one window."""
    design = np.polynomial.polynomial.polyvander(t / width, order) * model[:, None]
    coeff = np.linalg.lstsq(design / err[:, None], flux / err, rcond=None)[0]
    return (flux - design @ coeff) / err, coeff


class Individual(Fold):
    def __init__(self, obs, mode, profiled=False):
        super().__init__(obs, mode)
        d = obs.data
        good = d["FLAG"] == 0
        self.profiled = profiled
        self.t = d["DT"][good].astype(float)
        self.epoch = d["EPOCH"][good].astype(float)
        self.y = d["FLUX" if profiled else "FLUX_DET"][good].astype(float)
        self.s = d["FLUX_ERR" if profiled else "FLUX_DET_ERR"][good].astype(float)
        self.blocks = np.split(
            np.arange(len(self.t)), np.where(np.diff(self.epoch) != 0)[0] + 1
        )
        self.bases = [
            np.polynomial.polynomial.polyvander(
                self.t[i] / obs.row["T_OOT"], obs.orders[int(self.epoch[i[0]])]
            )
            / self.s[i, None]
            for i in self.blocks
        ]
        # SC boxcar-integrated curve; unit continuum outside the compact grid.
        self.knots = np.linspace(-0.17, 0.17, 4897)
        self.transit = Transit(obs.row, self.knots)
        self.z = self.y / self.s

    def predict(self, v):
        dp = v[self.names.index("period_sec")] if "period_sec" in self.names else 0
        at = self.t - self.epoch * dp / 86400
        return np.interp(
            at, self.knots, self.transit.evaluate(self.names, v), left=1.0, right=1.0
        )

    def data_res(self, v):
        model = self.predict(v)
        if not self.profiled:
            return (self.y - model) / self.s
        res = np.empty_like(model)
        for i, basis in zip(self.blocks, self.bases):
            X = basis * model[i, None]
            coeff = np.linalg.solve(X.T @ X, X.T @ self.z[i])
            res[i] = self.z[i] - X @ coeff
        return res


def event_design(obs, selected):
    """Recompute original 8 weighted quadrature nodes per bin for selected epochs."""
    d = obs.data
    ok = (d["FLAG"] == 0) & np.isin(d["EPOCH"], selected)
    t, y, s = (d[k][ok].astype(float) for k in ("DT", "FLUX_DET", "FLUX_DET_ERR"))
    grid = []
    weights = []
    mean = []
    error = []
    for lower, upper in zip(obs.edges[:-1], obs.edges[1:]):
        i = np.flatnonzero((t >= lower) & (t < upper))
        i = i[np.argsort(t[i])]
        parts = np.array_split(i, 8)
        w = s**-2
        grid.append([np.average(t[j], weights=w[j]) for j in parts])
        weights.append([w[j].sum() / w[i].sum() for j in parts])
        mean.append(np.average(y[i], weights=w[i]))
        error.append(w[i].sum() ** -0.5)
    return {
        "grid": np.array(grid),
        "weights": np.array(weights),
        "flux": np.array(mean),
        "error": np.array(error),
    }
