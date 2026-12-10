"""Cadence-level posterior predictive checks and a same-support compression control."""

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from koi97_bench_compare import reference
from koi97_bench_full import FullWindow
from koi97_expanded import NAMES, physical_samples, save_json
from koi97_projection import OUT


def observed_checks():
    s = FullWindow("real")
    inner = FullWindow("real", shoulders=False)
    raw = s.ref_obs[s.mask] / s.baseline
    p, _, _ = reference("full", "real")
    rng = np.random.default_rng(36088)
    sub = np.array([c[np.sort(rng.choice(len(c), 500, replace=False))] for c in p])
    v = sub.reshape(-1, 9)
    logw = np.array([inner.loglike(a) - s.loglike(a) for a in v])
    weights = np.exp(logw - logsumexp(logw))
    phys = physical_samples(s.row, v)

    def q(x, w):
        i = np.argsort(x)
        return np.interp(
            [0.16, 0.5, 0.84], (np.cumsum(w[i]) - 0.5 * w[i]) / sum(w), x[i]
        )

    rows = []
    for i, key in enumerate(NAMES):
        x = phys[:, i]
        w = weights
        o = q(x, np.ones(len(x)))
        n = q(x, w)
        rows.append(
            dict(
                param=key,
                full16=o[0],
                full50=o[1],
                full84=o[2],
                inner16=n[0],
                inner50=n[1],
                inner84=n[2],
                shift_in_full_halfwidth=(n[1] - o[1]) / ((o[2] - o[0]) / 2),
            )
        )
    pd.DataFrame(rows).to_csv(OUT / "shoulder_control.csv", index=False)
    save_json(
        OUT / "shoulder_control.json",
        dict(
            n=len(v),
            weight_ess=1 / (w @ w),
            max_weight=max(w),
            chain_weight_share=w.reshape(4, -1).sum(1),
            excluded_shoulders=int(((abs(s.raw.t) <= 0.20) & (~s.mask)).sum()),
        ),
    )
    use = np.abs(s.t) > 0.14
    events = s.ev[use]
    times = s.t[use]
    consecutive = (np.diff(events) == 0) & (np.diff(times) < 1.5 * 58.8488 / 86400)

    def correlation(flux, model):
        z = (flux[use] - model[use]) / s.s[use]
        # Remove each event-side's local mean identically for observed and replicate.
        groups = events * 2 + (times > 0)
        count = np.bincount(groups)
        z -= np.bincount(groups, z)[groups] / count[groups]
        return np.corrcoef(z[:-1][consecutive], z[1:][consecutive])[0, 1]

    rows = []
    for i in rng.choice(len(v), 256, replace=False):
        a = v[i]
        base, d = s.simulate_flux(a, rng)
        model = s.mean_curve(a)
        rows.append(
            [correlation(raw, model), correlation(base + np.exp(a[-1]) * d, model)]
        )
    pd.DataFrame(rows, columns=["observed_lag1", "replicate_lag1"]).to_csv(
        OUT / "observed_autocorrelation.csv", index=False
    )


if __name__ == "__main__":
    observed_checks()
