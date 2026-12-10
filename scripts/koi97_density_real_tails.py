"""Rao-Blackwellized tail probabilities conditional on broad-prior R1 MCMC draws."""

import numpy as np
import pandas as pd
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq
from scipy.special import logsumexp

from koi97_density_scan import OUT, OLD, WIDE, Projection
from koi97_density_metrics import latest
from koi97_expanded import orbit, save_json


def conditional(s, y, at, quadrature):
    """Integrate the exact conditional density in standardized z_k at fixed other v."""

    def value(z):
        v = at.copy()
        v[6] = z
        return orbit(s.row, v)[0]

    cuts = [-12.0, -8.0, -5.0, -3.0, -1.0, 0.0, 1.0, 3.0, 5.0, 8.0, 12.0]
    for boundary in (*WIDE, *OLD):
        if value(-12) > boundary > value(12):
            cuts.append(brentq(lambda z: value(z) - boundary, -12, 12))
    cuts = sorted(cuts)
    nodes, weights = quadrature
    sums = [[], [], []]
    for left, right in zip(cuts[:-1], cuts[1:]):
        mid = (left + right) / 2
        lr = value(mid)
        if not WIDE[0] < lr < WIDE[1]:
            continue
        ix = 0 if lr < OLD[0] else 2 if lr > OLD[1] else 1
        for z, weight in zip(mid + (right - left) * nodes / 2, weights):
            v = at.copy()
            v[6] = z
            try:
                sums[ix].append(
                    s.loglike(v, y) - 0.5 * z * z + np.log(weight * (right - left) / 2)
                )
            except ValueError:
                pass
    logs = np.array([logsumexp(part) if part else -np.inf for part in sums])
    return np.exp(logs - logsumexp(logs))[[0, 2]]


def main():
    s = Projection("R1")
    s.raw.transit.density_bounds = WIDE
    chain, info, tag = latest("real", "wide")
    assert info["passed"]
    nodes = leggauss(6)
    dense = leggauss(12)
    rows = []
    for j, states in enumerate(chain):
        for i, v in enumerate(states[np.linspace(0, len(states) - 1, 32, dtype=int)]):
            lo, hi = conditional(s, s.real, v, nodes)
            check = conditional(s, s.real, v, dense) if i % 8 == 0 else [np.nan, np.nan]
            rows.append(
                dict(
                    chain=j,
                    index=i,
                    lower=lo,
                    upper=hi,
                    lower_dense=check[0],
                    upper_dense=check[1],
                )
            )
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "real_conditional_tails.csv", index=False)
    out = dict(source=tag, outer_draws=len(d), nodes_per_piece=6, verification_nodes=12)
    for key in ("lower", "upper"):
        means = d.groupby("chain")[key].mean()
        out[key] = d[key].mean()
        out[key + "_chain_means"] = means.tolist()
        out[key + "_chain_se"] = means.std(ddof=1) / np.sqrt(len(means))
        out[key + "_max_quadrature_difference"] = (
            (d[key] - d[key + "_dense"]).abs().max()
        )
    save_json(OUT / "real_conditional_tails.json", out)


if __name__ == "__main__":
    main()
