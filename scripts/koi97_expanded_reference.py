"""Metropolis comparisons using exact Gaussian likelihoods of the declared summaries."""

import argparse
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from koi97_ablate import posterior
from koi97_expanded import FIXED_SD, OUT, SD_GRID, Experiment, orbit, save_json
from scipy.optimize import minimize


class Reference:
    def __init__(self, experiment, y, stage, event, full):
        self.s = experiment
        self.obs = experiment.raw.obs
        self.y = y
        self.stage = stage
        self.event = event
        self.full = full
        n = 8 if stage == "A" else 9
        self.names = experiment.raw.names[:n]
        self.lo = experiment.raw.lo[:n]
        self.hi = experiment.raw.hi[:n]

    def logposterior(self, x):
        v = np.r_[x, np.log(FIXED_SD)] if self.stage == "A" else x
        if self.full:
            return self.s.raw.logposterior(v)
        return self.s.loglike(v, self.y, self.event) - 0.5 * np.sum(v[5:7] ** 2)


def reference(s, y, label, stage, event, full, n):
    t = perf_counter()
    model = Reference(s, y, stage, event, full)
    x, L, _, cdf = s.embed(y)
    dim = len(model.lo)
    z = np.r_[x[:5], 0.0, 0.0, x[-1], np.interp(0.5, cdf, SD_GRID) if event else -5.0][
        :dim
    ]
    z[:5] = np.clip(z[:5], model.lo[:5] + 0.0001, model.hi[:5] - 0.0001)
    # Include timing/e cos(omega) covariance in the proposal; target remains exact.
    ids = [0, 1, 2, 3, 4, 7]
    cov = np.eye(dim)
    cov[np.ix_(ids, ids)] = L @ L.T
    if dim == 9:
        cov[-1, -1] = (
            max(
                0.1, (np.interp(0.84, cdf, SD_GRID) - np.interp(0.16, cdf, SD_GRID)) / 2
            )
            ** 2
            if event
            else 3.0
        )
    for j in (5, 6):
        d = z.copy()
        d[j] += 0.01
        slope = (orbit(s.row, z)[3] - orbit(s.row, d)[3]) / 0.01
        cov[7, j] = cov[j, 7] = slope
        cov[7, 7] += slope**2
    if full:
        # Real-data full reference only: old chains initialize numerical proposals.
        from koi97_events import DEST

        prev = np.load(DEST / "event_noise_chain.npz")["chain"][:, :, :dim].reshape(
            -1, dim
        )
        z = np.median(prev, axis=0)
        cov = np.cov(prev.T)
    pre = np.linalg.cholesky(cov)

    def obj(u):
        v = z + pre @ u
        if np.any(v <= model.lo) or np.any(v >= model.hi):
            return 1e30
        try:
            return -model.logposterior(v)
        except ValueError:
            return 1e30

    opt = minimize(
        obj,
        np.zeros(dim),
        method="BFGS",
        jac="3-point",
        options={"maxiter": 70, "gtol": 0.003},
    )
    center = z + pre @ opt.x
    # Retain prior-scale proposal when quasi-Newton sees a boundary.
    H = opt.hess_inv
    lam, U = np.linalg.eigh((H + H.T) / 2)
    cov = pre @ ((U * np.clip(lam, 0.07, 15)) @ U.T) @ pre.T
    info = posterior(
        model,
        SimpleNamespace(x=center),
        label,
        10300 + sum(map(ord, label)),
        n,
        cov,
        output_dir=OUT,
    )
    info.update(
        seconds=perf_counter() - t,
        mode=center,
        optimizer=str(opt.message),
        full=full,
        stage=stage,
        event=event,
        nsteps=n,
    )
    save_json(OUT / (label + ".json"), info)
    print(label, info["quantiles"][-1], max(info["rhat"]), min(info["ess"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("obs")
    p.add_argument("model", nargs="+")
    p.add_argument("--steps", type=int, default=1100)
    a = p.parse_args()
    s = Experiment()
    for key in a.model:
        stage = key[0]
        y = (
            s.real
            if a.obs == "real"
            else np.load(OUT / "test.npz")["y"][int(a.obs), int(stage == "B")]
        )
        reference(
            s,
            y,
            "ref_" + a.obs + "_" + key,
            stage,
            "event" in key,
            "full" in key,
            a.steps,
        )
