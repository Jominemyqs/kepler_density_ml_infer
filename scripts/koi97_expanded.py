"""KOI-97 linear summaries of the existing Gaussian event-window experiment."""

import json

import numpy as np
from koi97_event_noise import EventNoise
from koi97_events import DEST, Events
from koi97_models import Transit, physical
from model import scaled_axis
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import least_squares

OUT = DEST.parent / "koi97_expanded_npe"
FIXED_SD = 0.007
SD_GRID = np.linspace(-8, -2, 241)
NAMES = [
    "rho_kg_m3",
    "b",
    "radius_ratio",
    "q1",
    "q2",
    "h",
    "k",
    "epoch_seconds",
    "depth_sd",
]


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=lambda x: np.asarray(x).tolist()))


def orbit(row, v):
    """Array version of eclipse-component transform and first-order time of minimum z."""
    v = np.asarray(v)

    def component(j, key):
        z = v[..., j]
        return row[key] + z * np.where(
            z >= 0, abs(row[key + "_EUP"]), abs(row[key + "_ELO"])
        )

    h, k = component(5, "ECOSW"), component(6, "ESINW")
    e2 = h * h + k * k
    g = (1 + k) / np.sqrt(1 - e2)
    logrho = v[..., 0] - 3 * np.log10(g)
    a = scaled_axis(logrho, row["NEA_PERIOD"])
    ci = v[..., 1] * (1 + k) / (a * (1 - e2))
    dt = (
        -row["NEA_PERIOD"]
        * 86400
        / (2 * np.pi)
        * (1 - e2) ** 1.5
        / (1 + k) ** 3
        * h
        * ci**2
        / (1 - ci**2)
    )
    return logrho, h, k, dt


def physical_samples(row, v):
    logrho, h, k, _ = orbit(row, v)
    return np.column_stack([10**logrho, v[:, 1:5], h, k, v[:, 7], np.exp(v[:, 8])])


class Experiment:
    def __init__(
        self,
        excluded_quarters=(),
        half_window=0.17,
        continuum_edge=0.20,
        observation_flux=None,
    ):
        self.raw = EventNoise(Events())
        self.eclipse_scale = 1.0
        m = self.raw
        self.row = m.obs.row
        if observation_flux is not None:
            m.y = np.asarray(observation_flux)
            if m.y.shape != m.t.shape or not np.isfinite(m.y).all():
                raise ValueError("raw event flux shape or values")
        if half_window != 0.17:
            n = 12 * int(np.ceil(4896 * half_window / (12 * 0.17)))
            m.knots = np.linspace(-half_window, half_window, n + 1)
            m.transit = Transit(self.row, m.knots)
        self.edges = np.r_[
            np.linspace(-half_window, -0.015, 41), np.linspace(0.015, half_window, 41)
        ]
        self.nb = len(self.edges) - 1
        self.central = self.nb // 2
        self.wing = np.arange(self.nb) != self.central
        self.mask = (m.t >= self.edges[0]) & (m.t < self.edges[-1])
        if excluded_quarters:
            excluded = [
                e for e in m.obs.epochs if m.obs.quarter(e) in excluded_quarters
            ]
            self.mask &= ~np.isin(m.epoch, excluded)
        self.t = m.t[self.mask]
        self.ev = np.searchsorted(m.obs.epochs, m.epoch[self.mask])
        self.bin = np.searchsorted(self.edges, self.t, side="right") - 1
        self.idx = self.ev * self.nb + self.bin
        ne = len(m.blocks)
        means = []
        basis = []
        self.cal = []
        for i, X in zip(m.blocks, m.bases):
            outer = abs(m.t[i]) > continuum_edge
            if outer.sum() < X.shape[1] or np.linalg.matrix_rank(X[outer]) < X.shape[1]:
                raise ValueError(
                    "archive does not identify the event continuum polynomial"
                )
            center = np.zeros(X.shape[1])
            center[0] = 1
            A = X[outer]
            cov = np.linalg.inv(A.T @ A + np.eye(len(center)) / 0.05**2)
            c = center + cov @ (A.T @ ((m.y[i] / m.s[i])[outer] - A @ center))
            poly = X * m.s[i, None]
            B = poly @ c
            keep = self.mask[i]
            means.extend(B[keep])
            basis.append(
                np.pad(
                    (poly[keep] @ np.linalg.cholesky(cov)) / B[keep, None],
                    ((0, 0), (0, 3 - len(c))),
                )
            )
            self.cal.append((c, cov))
        self.baseline = np.array(means)
        self.basis = np.vstack(basis)
        self.s = m.s[self.mask] / self.baseline
        self.w = self.s**-2
        size = ne * self.nb
        self.count = np.bincount(self.idx, minlength=size).reshape(ne, -1)
        self.sumw = np.bincount(self.idx, self.w, minlength=size).reshape(ne, -1)
        self.den = self.sumw.sum(0)
        self.frac = self.sumw / self.den
        self.good = self.sumw[:, self.central] > 0
        self.cs = self.sumw[self.good, self.central] ** -0.5
        self.err = self.den**-0.5
        self.real = self.compress(m.y[self.mask] / self.baseline)
        self.quad = []
        self.qw = []
        for j in range(self.nb):
            i = np.where(self.bin == j)[0]
            parts = np.array_split(i[np.argsort(self.t[i])], 6)
            self.quad.append([np.average(self.t[p], weights=self.w[p]) for p in parts])
            self.qw.append([self.w[p].sum() / self.den[j] for p in parts])
        self.qw = np.array(self.qw)
        self.fast = Transit(self.row, np.ravel(self.quad))
        self.shape_names = ["logrho_app", "b", "ror", "q1", "q2", "offset_sec"]

    def prior(self, rng):
        while True:
            lrlo, lrhi = self.raw.transit.density_bounds
            logrho, b, r = rng.uniform(
                np.r_[lrlo, self.raw.lo[1:3]], np.r_[lrhi, self.raw.hi[1:3]]
            )
            v = np.r_[
                logrho,
                b,
                r,
                rng.uniform(size=2),
                self.eclipse_scale * rng.normal(size=2),
                rng.uniform(-300, 300),
                rng.uniform(-8, -2),
            ]
            actual, *_ = orbit(self.row, v)
            v[0] += logrho - actual
            if np.all(v > self.raw.lo) and np.all(v < self.raw.hi):
                try:
                    physical(self.row, self.raw.names, v)
                    # Enforce the same detached-orbit restriction as Transit.
                    _, h, k, _ = orbit(self.row, v)
                    if (
                        scaled_axis(logrho, self.row["NEA_PERIOD"])
                        * (1 - np.hypot(h, k))
                        > 1 + r
                    ):
                        return v
                except ValueError:
                    pass

    def cell(self, y):
        return np.bincount(self.idx, self.w * y, minlength=self.sumw.size).reshape(
            self.sumw.shape
        )

    def compress(self, y):
        sums = self.cell(y)
        return np.r_[
            sums.sum(0) / self.den,
            sums[self.good, self.central] / self.sumw[self.good, self.central],
        ]

    def mean_curve(self, v):
        knots = self.raw.transit.evaluate(self.raw.names, v)
        return np.interp(self.t, self.raw.knots, knots)

    def simulate_flux(self, v, rng, noise=None):
        """Direct Gaussian draw conditional on the ancillary outer-wing observations."""
        m = self.mean_curve(v)
        a = rng.normal(size=(len(self.cal), 3))
        baseline = 1 + np.sum(self.basis * a[self.ev], axis=1)
        amp = rng.normal(size=len(self.cal))[self.ev]
        noise = rng.normal(size=len(m)) if noise is None else noise
        base = m * baseline + self.s * noise
        d = (m - 1) / self.baseline * amp
        return base, d

    def simulate_pair(self, v, rng, noise=None):
        base, d = self.simulate_flux(v, rng, noise)
        return np.array(
            [self.compress(base + s * d) for s in (FIXED_SD, np.exp(v[-1]))]
        )

    def moments(self, v):
        """Exact push-forward of event baselines, depths, and white measurement noise."""
        m = self.mean_curve(v)
        den = np.where(self.sumw > 0, self.sumw, 1)
        U = np.stack(
            [self.cell(m * x) / den for x in self.basis.T]
            + [self.cell((m - 1) / self.baseline) * np.exp(v[-1]) / den],
            axis=-1,
        )
        mean = self.compress(m)
        weighted = U * self.frac[:, :, None]
        F = weighted.transpose(1, 0, 2).reshape(self.nb, -1)
        cov = F @ F.T + np.diag(self.err**2)
        C = U[self.good, self.central]
        var = self.cs**2 + (C * C).sum(1)
        cross = np.einsum("ebd,ed->be", weighted[self.good][:, self.wing], C)
        return mean, cov, cross, var

    def loglike(self, v, y, event):
        mean, cov, cross, var = self.moments(v)
        r = y - mean
        f = r[: self.nb]
        independent = 0.0
        if event:
            c = r[self.nb :]
            f = f[self.wing] - cross @ (c / var)
            cov = cov[self.wing][:, self.wing] - (cross / var) @ cross.T
            independent = np.sum(c * c / var + np.log(var))
        chol = cho_factor(cov, lower=True)
        return -0.5 * (
            independent + f @ cho_solve(chol, f) + 2 * np.log(np.diag(chol[0])).sum()
        )

    def fast_curve(self, x):
        # Fitting coordinate can exceed the prior on physical density for an eccentric transit.
        # Circular fit uses a free effective period-equivalent a through the same batman fields.
        p = self.fast.p
        p.a = scaled_axis(x[0], p.per)
        p.inc = np.degrees(np.arccos(x[1] / p.a))
        p.rp = x[2]
        p.t0 = x[5] / 86400
        root = np.sqrt(x[3])
        p.u = [2 * root * x[4], root * (1 - 2 * x[4])]
        return (self.fast.model.light_curve(p).reshape(self.qw.shape) * self.qw).sum(1)

    def embed(
        self,
        y,
        start_b=0.52,
        return_score=False,
        *,
        fit_limb_upper=(1.15, 1.18),
        fit_start=None,
    ):
        f = y[: self.nb]
        # Broad numerical fit bounds decouple the local coordinate system from the scientific priors.
        lower = np.array([1.55, 0.045, 0.04, 0.0001, 0.0001, -900])
        upper = np.array([3.95, 0.94, 0.145, *fit_limb_upper, 900])
        if hasattr(self, "fit_box"):
            lower[:3], upper[:3] = self.fit_box

        def residual(x):
            return (self.fast_curve(x) - f) / self.err

        res = least_squares(
            residual,
            [2.65, start_b, 0.085, 0.4, 0.36, 0] if fit_start is None else fit_start,
            bounds=(lower, upper),
            x_scale=[0.3, 0.25, 0.02, 0.3, 0.3, 100],
            max_nfev=90,
            ftol=1e-6,
        )
        embedding = self.embedding_at_fit(y, res.x, res.jac, res.fun)
        return (embedding, 2 * res.cost) if return_score else embedding

    def embedding_at_fit(self, y, x, jacobian, standardized_residual):
        f = y[: self.nb]
        # Fisher preconditioner with finite prior-width regularization for weak shape directions.
        scales = np.array([0.4, 0.25, 0.02, 0.3, 0.3, 200])
        J = jacobian * scales
        cov = np.linalg.inv(J.T @ J + np.eye(6)) * np.outer(scales, scales)
        L = np.linalg.cholesky(cov)
        # Central bin scatter likelihood. Uses actual per-event uncertainties and
        # an unknown common depth projected out, for a compact encoder and s_d transform.
        cdf = self.scatter_cdf(f, y[self.nb :])
        ctx = np.r_[
            x / scales,
            np.log(np.diag(L) / scales),
            [u.mean() for u in np.array_split(standardized_residual, 12)],
        ]
        return x, L, ctx, cdf

    def scatter_cdf(self, f, c):
        depth = max(1e-4, 1 - f[self.central])
        var = self.cs**2 + (depth * np.exp(SD_GRID[:, None])) ** 2
        w = 1 / var
        avg = w @ c / w.sum(1)
        logp = -0.5 * (
            (w * (c - avg[:, None]) ** 2).sum(1) + np.log(var).sum(1) + np.log(w.sum(1))
        )
        p = np.exp(logp - max(logp))
        cdf = np.r_[0, np.cumsum((p[:-1] + p[1:]) / 2)]
        cdf /= cdf[-1]
        return cdf


def split(seed, n, name):
    from time import perf_counter

    begin = perf_counter()
    s = Experiment()
    buf = {k: [] for k in ["v", "y", "center", "L", "ctx", "cdf"]}
    for i in range(n):
        rng = np.random.default_rng([seed, i])
        v = s.prior(rng)
        ys = s.simulate_pair(v, rng)
        embeds = [s.embed(y) for y in ys]
        for k, a in zip(buf, (v, ys, *zip(*embeds))):
            buf[k].append(a)
    np.savez_compressed(OUT / (name + ".npz"), **buf)
    save_json(
        OUT / (name + ".json"),
        {"seed": seed, "n": n, "seconds": perf_counter() - begin},
    )
    print(name, n, perf_counter() - begin, flush=True)


def record_configuration():
    import hashlib
    import importlib.metadata as im
    import sys

    from shared_segments import FILE

    s = Experiment()
    train = ["pilot", *[f"train{i}" for i in range(1, 7)]]
    files = train + ["validation", "calibration", "test"]
    edge_model = Transit(s.row, np.array([-0.17, 0.17]))
    edges = []
    for file in files:
        for v in np.load(OUT / (file + ".npz"))["v"]:
            edges.append(1 - edge_model.evaluate(s.raw.names, v).min())
    with FILE.open("rb") as raw:
        digest = hashlib.file_digest(raw, "sha256").hexdigest()
    save_json(
        OUT / "configuration.json",
        {
            "target": s.row["KOI"],
            "source_FITS_SHA256": digest,
            "period_days": s.row["NEA_PERIOD"],
            "epoch_BKJD": s.row["NEA_T0_BKJD"],
            "fixed_sd": FIXED_SD,
            "outer_days": 0.20,
            "inner_days": 0.17,
            "sc_seconds": 58.8488,
            "exposure_nodes": 5,
            "actual_inner_points": len(s.t),
            "outer_points": sum(abs(s.raw.t) > 0.20),
            "epochs": s.raw.obs.epochs,
            "internal_columns": s.raw.names,
            "physical_columns": NAMES,
            "grid_edge_draws": len(edges),
            "grid_edge_noncontinuum": sum(np.asarray(edges) > 1e-9),
            "edge_max_ppm": max(edges) * 1e6,
            "versions": {
                k: im.version(k)
                for k in ["zuko", "torch", "batman-package", "scipy", "numpy"]
            },
            "python": sys.version,
            "train_files": train,
            "network_seed": 8120,
        },
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("seed", type=int, nargs="?")
    p.add_argument("n", type=int, nargs="?")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.name == "configuration":
        record_configuration()
    elif args.seed is not None and args.n is not None:
        split(args.seed, args.n, args.name)
    else:
        p.error("A simulation split requires its name, seed and size")
