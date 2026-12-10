"""Prior-certified windows and paired raw-event injections on archived KOI-97 times."""

import argparse
from time import perf_counter
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from koi97_prior_audit import design, OUT as OLD
from koi97_models import Transit
from koi97_expanded import orbit, save_json
from model import scaled_axis
from koi97_robust import OUT


def certificate(s, n=40, nphi=900):
    """Interval enclosure over both eclipse components and inferior true longitude."""
    row = s.row

    def bounds(key):
        return np.linspace(
            row[key] - 12 * abs(row[key + "_ELO"]),
            row[key] + 12 * abs(row[key + "_EUP"]),
            n + 1,
        )

    h, k = bounds("ECOSW"), bounds("ESINW")
    # Batman's reference conjunction f=pi/2-omega. Set u=|f-fconj|.
    ph = np.linspace(0, np.pi / 2, nphi + 1)
    sin = np.sin(ph)
    cos = np.cos(ph)
    worst = 0.0
    period = row["NEA_PERIOD"]
    for hlo, hhi in zip(h[:-1], h[1:]):
        for klo, khi in zip(k[:-1], k[1:]):
            e2max = max(hlo * hlo, hhi * hhi) + max(klo * klo, khi * khi)
            e2min = max(0, hlo, -hhi) ** 2 + max(0, klo, -khi) ** 2
            a0 = max(
                scaled_axis(s.raw.transit.density_bounds[0], period),
                scaled_axis(s.raw.lo[0], period) * np.sqrt(1 - e2max) / (1 + khi),
            )
            for qlo, qhi in ((hlo, hhi), (-hhi, -hlo)):
                # 1+e*cos(f) = 1+k*cos(u) +/- h*sin(u). Outward boxes on monotone sin/cos.
                dlow = (
                    1
                    + klo * (cos[1:] if klo >= 0 else cos[:-1])
                    + qlo * (sin[:-1] if qlo >= 0 else sin[1:])
                )
                dhi = (
                    1
                    + khi * (cos[:-1] if khi >= 0 else cos[1:])
                    + qhi * (sin[1:] if qhi >= 0 else sin[:-1])
                )
                zlo = a0 * (1 - e2max) * sin[:-1] / dhi
                possible = np.flatnonzero(zlo <= 1 + s.raw.hi[2])
                if len(possible):
                    time = (
                        period
                        / (4 * nphi)
                        * (1 - e2min) ** 1.5
                        * np.sum(dlow[: possible[-1] + 1] ** -2)
                    )
                    worst = max(worst, time)
    return worst + max(abs(s.raw.lo[7]), abs(s.raw.hi[7])) / 86400 + 58.8488 / 2 / 86400


def safe_design():
    s = design("P1")
    guard = np.ceil(certificate(s) * 100) / 100
    if guard >= min(max(abs(s.raw.t[i])) for i in s.raw.blocks):
        raise ValueError("archive cannot certify a continuum in every event")
    return design("P1", half_window=guard, continuum_edge=guard), guard


def injection(s, v, guard, rng):
    m = s.raw
    y = m.y.copy()
    # Condition on the actual safe outer data, simulate all other measurements.
    tmodel = m.transit.evaluate(m.names, v)
    for i, X, (center, cov) in zip(m.blocks, m.bases, s.cal):
        use = abs(m.t[i]) <= guard
        sel = i[use]
        curve = np.interp(m.t[sel], m.knots, tmodel)
        coeff = rng.multivariate_normal(center, cov)
        y[sel] = (
            curve * ((X[use] * m.s[sel, None]) @ coeff)
            + (curve - 1) * rng.normal(0, np.exp(v[-1]))
            + m.s[sel] * rng.normal(size=len(sel))
        )
    return y


def conditioned(s, raw):
    # Rebuild the legacy OOT-conditioned operator for this observation.
    return design("P1", observation_flux=raw)


def oracle(s, v, global_nodes=43, local_nodes=111):
    """1D conditional log-density inference on the entire physical prior, others known."""

    lo, hi = s.raw.transit.density_bounds
    off = v[0] - orbit(s.row, v)[0]
    lo = max(lo, s.raw.lo[0] - off) + 1e-9
    hi = min(hi, s.raw.hi[0] - off) - 1e-9

    def cost(x):
        p = v.copy()
        p[0] = x + off
        try:
            return -s.loglike(p, s.real)
        except ValueError:
            return 1e25

    t = perf_counter()
    grid = np.linspace(lo, hi, global_nodes)
    f = np.array([cost(x) for x in grid])
    i = np.argmin(f)
    opt = minimize_scalar(
        cost,
        bounds=(grid[max(0, i - 1)], grid[min(i + 1, len(grid) - 1)]),
        method="bounded",
        options={"xatol": 1e-8},
    )
    c = opt.x
    dx = 0.00005
    # Local quadrature only after scanning the full prior at fixed remaining coordinates.
    width = (
        dx / np.sqrt(max(1e-9, cost(c + dx) + cost(c - dx) - 2 * opt.fun))
        if lo + dx < c < hi - dx
        else 0.001
    )
    width = np.clip(width, 1e-5, 0.2)
    x = np.unique(
        np.r_[
            grid,
            np.linspace(max(lo, c - 12 * width), min(hi, c + 12 * width), local_nodes),
            c,
        ]
    )
    ll = np.array([-cost(xx) for xx in x])
    w = np.exp(ll - ll.max())
    # Avoid trapezoidal mass spanning a long gap outside the local support at a prior edge.
    cum = np.r_[0, np.cumsum((w[1:] + w[:-1]) * np.diff(x) / 2)]
    q = np.interp([0.025, 0.16, 0.5, 0.84, 0.975], cum / cum[-1], x)
    return q, perf_counter() - t


def audit():
    s, guard = safe_design()
    m = s.raw
    rows = []
    for j, i in enumerate(m.blocks):
        t = m.t[i]
        p = len(s.cal[j][0])
        rows.append(
            (
                m.epoch[i[0]],
                p - 1,
                sum(t < -guard),
                sum(t > guard),
                len(i),
                np.linalg.cond(m.bases[j][abs(t) > guard]),
            )
        )
    pd.DataFrame(rows, columns="epoch order left right n condition".split()).to_csv(
        OUT / "window_events.csv", index=False
    )
    d = np.load(OLD / "P1/test.npz")
    v = d["v"]
    edge = d["edge"]
    flag = edge[:, [0, 3]].max(1) > 1e-6
    tr = Transit(s.row, np.array([-guard, guard]))
    tr.density_bounds = s.raw.transit.density_bounds
    q = np.array([max(1 - tr.evaluate(m.names, t)) for t in v])
    pd.DataFrame(
        dict(
            case=np.arange(len(v)),
            old_deficit_ppm=edge[:, [0, 3]].max(1) * 1e6,
            flag=flag,
            new_deficit_ppm=q * 1e6,
        )
    ).to_csv(OUT / "window_legacy192.csv", index=False)
    save_json(
        OUT / "window_config.json",
        dict(
            certificate=certificate(s),
            guard=guard,
            extent=[min(m.t), max(m.t)],
            measurements=len(s.t),
            old_measurements=len(design("P1").t),
            orders=np.unique([r[1] for r in rows], return_counts=True)[1],
            known_edge_cases=int(sum(flag)),
            oracle="8 parameters fixed at injection; independent log-density quadrature; no truth in window construction",
            seed=610781,
        ),
    )


def evaluate(start, end, stress=False):
    s, guard = safe_design()
    rows = []
    for i in range(start, end):
        rng = np.random.default_rng([610781, i, int(stress)])
        tr = Transit(s.row, np.array([-0.2, 0.2]))
        tr.density_bounds = s.raw.transit.density_bounds
        while True:
            v = s.prior(rng)
            deficit = max(1 - tr.evaluate(s.raw.names, v))
            if not stress or deficit > 1e-6:
                break
        raw = injection(s, v, guard, rng)
        old = conditioned(s, raw)
        s.real = s.compress(raw[s.mask] / s.baseline)
        truth = orbit(s.row, v)[0]
        for name, obs in (("legacy", old), ("safe", s)):
            q, cost = oracle(obs, v)
            rows.append(
                dict(
                    case=i,
                    stress=stress,
                    procedure=name,
                    truth=truth,
                    deficit=deficit,
                    q025=q[0],
                    q16=q[1],
                    q50=q[2],
                    q84=q[3],
                    q975=q[4],
                    covered=q[1] <= truth <= q[3],
                    seconds=cost,
                )
            )
        if i == start:
            np.savez_compressed(
                OUT / f"window_pair_{int(stress)}_{i}.npz",
                raw=raw,
                v=v,
                old=old.real,
                safe=s.real,
            )
        pd.DataFrame(rows).to_csv(
            OUT / f"window_{int(stress)}_{start}_{end}.csv", index=False
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--range", nargs=2, type=int)
    p.add_argument("--stress", action="store_true")
    a = p.parse_args()
    if a.range:
        evaluate(*a.range, a.stress)
    else:
        audit()
