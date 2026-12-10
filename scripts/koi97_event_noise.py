"""Bayesian sensitivity to a shared variance in the transit-depth direction."""

import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
from koi97_ablate import posterior
from koi97_events import DEST, Events, write_json
from koi97_models import Fold, Individual, event_design, physical
from scipy.optimize import minimize, minimize_scalar


def gaussian_window(z, X, d, sd):
    """Integrate linear baseline deviations N(0,.05² I) and one N(0,sd²) depth."""
    prec = 0.05**-2
    gram = X.T @ X + np.eye(X.shape[1]) * prec
    cross = X.T @ d
    right = np.column_stack([X.T @ z, cross])
    beta, projected = np.linalg.solve(gram, right).T
    res = z - X @ beta
    chi = res @ res + prec * (beta @ beta)
    amplitude = d @ res
    norm = d @ d - cross @ projected
    var = 1 + sd**2 * norm
    objective = (
        chi
        + np.linalg.slogdet(gram / prec)[1]
        + np.log(var)
        - sd**2 * amplitude**2 / var
    )
    return objective, amplitude, norm


class EventNoise(Individual):
    def __init__(self, obs):
        super().__init__(obs, "combined_timed", True)
        self.names = self.names + ["log_depth_sd"]
        self.lo = np.r_[self.lo, -8]
        self.hi = np.r_[self.hi, -2]

    def evaluate(self, v, details=False):
        pred = self.predict(v)
        total = 0.0
        events = []
        for i, basis in zip(self.blocks, self.bases):
            model = pred[i]
            z = (self.y[i] - model) / self.s[i]
            d = (model - 1) / self.s[i]
            obj, amplitude, norm = gaussian_window(
                z, basis * model[:, None], d, np.exp(v[-1])
            )
            total += obj
            if details:
                events.append([amplitude / norm, norm**-0.5])
        return np.array(events) if details else total

    def logposterior(self, v):
        return -0.5 * (self.evaluate(v) + v[5] ** 2 + v[6] ** 2)


def cross_validate(m):
    quarters = np.array([m.obs.quarter(e) for e in m.obs.epochs])
    out = []
    for q in np.unique(quarters):
        mask = quarters != q
        fold = Fold(m.obs, "B1", event_design(m.obs, m.obs.epochs[mask]))
        fit = fold.fit()
        row = m.obs.row
        circular_z = [
            -row[key] / abs(row[key + ("_EUP" if row[key] < 0 else "_ELO")])
            for key in ("ECOSW", "ESINW")
        ]
        v = np.r_[fit.x, circular_z, 0.0, -5.0]
        a, s = m.evaluate(v, True).T

        def score(sd, mask, a=a, s=s):
            var = s[mask] ** 2 + sd**2
            return -0.5 * np.sum(np.log(2 * np.pi * var) + a[mask] ** 2 / var)

        opt = minimize_scalar(
            lambda sd, mask=mask: -score(sd, mask), bounds=(0, 0.1), method="bounded"
        )
        out.append(
            {
                "quarter": q,
                "train_depth_sd": opt.x,
                "test_delta_log_score": score(opt.x, ~mask) - score(0, ~mask),
            }
        )
    pd.DataFrame(out).to_csv(DEST / "depth_variance_holdout.csv", index=False)


def main():
    t = time.perf_counter()
    m = EventNoise(Events())
    base = np.load(DEST / "combined_timed_chain.npz")["chain"][:, :, :-1].reshape(-1, 8)
    center = np.r_[np.median(base, axis=0), np.log(0.006)]
    # Use timed folded-chain covariance only to precondition proposals and optimization.
    cov = np.zeros((9, 9))
    cov[:8, :8] = np.cov(base.T)
    cov[-1, -1] = 0.14**2
    L = np.linalg.cholesky(cov)

    def nll(u):
        v = center + L @ u
        if np.any(v <= m.lo) or np.any(v >= m.hi):
            return 1e20
        return -m.logposterior(v)

    opt = minimize(
        nll, np.zeros(9), method="BFGS", jac="3-point", options={"gtol": 0.002}
    )
    center = center + L @ opt.x
    fit_time = time.perf_counter() - t
    t = time.perf_counter()
    post = posterior(m, SimpleNamespace(x=center), "event_noise", 9729, 1550, cov)
    chain = np.load(DEST / "event_noise_chain.npz")["chain"]
    rng = np.random.default_rng(9729)
    flat = chain.reshape(-1, chain.shape[-1])
    observed = []
    rep_sd = []
    for p in flat[rng.choice(len(flat), 350, replace=False)]:
        a, s = m.evaluate(p[:-1], True).T
        variance = s**2 + np.exp(2 * p[-2])
        observed.append(np.std(a / np.sqrt(variance), ddof=1))
        rep_sd.append(np.std(rng.normal(size=len(a)), ddof=1))
    post.update(
        best=center,
        best_rho=10 ** physical(m.obs.row, m.names, center)[0],
        optimizer_success=bool(opt.success),
        optimizer_message=str(opt.message),
        fit_seconds=fit_time,
        sample_and_check_seconds=time.perf_counter() - t,
        depth_sd=np.exp(post["quantiles"][-2]),
        event_scatter_observed=np.median(observed),
        event_scatter_replicate_interval=np.quantile(rep_sd, [0.025, 0.975]),
        event_scatter_upper_fraction=np.mean(np.array(rep_sd) >= observed),
    )
    write_json("event_noise.json", post)
    cross_validate(m)


if __name__ == "__main__":
    main()
