"""Read-only target configurations, cadence-integrated injections and controlled folds."""

import sys
import numpy as np
import batman
from astropy.io import fits
from archive import ROOT, rows
from model import LOW, HIGH, Simulator, scaled_axis

sys.path.insert(0, str(ROOT))
import detrend

FILE = ROOT / "Kepler_69KOI_transit_segments.fits"
OUT = ROOT / "results/shared97"


def load(koi):
    with fits.open(FILE) as h:
        targets = h["TARGETS"].data
        row = targets[targets["KOI"] == koi][0]
        return dict(zip(targets.names, row)), {
            c: np.array(h[koi].data[c]) for c in h[koi].columns.names
        }


def eccentricity(row, rng, n):
    """Independent signed half-normal deviations (equal-tail convention); truncate e<1."""
    out = []
    while sum(len(v) for v in out) < n:
        if row["SAMPLE"] == "occultation":
            axes = []
            for field in ["ECOSW", "ESINW"]:
                z = rng.normal(size=n)
                axes.append(
                    row[field]
                    + z
                    * np.where(
                        z > 0, abs(row[field + "_EUP"]), abs(row[field + "_ELO"])
                    )
                )
            h, k = axes
        else:
            scale = row["ECC_PRIOR_PARAM"]
            e = (rng.rayleigh if row["SAMPLE"] == "multiplanet" else rng.exponential)(
                scale, n
            )
            w = rng.uniform(-np.pi, np.pi, n)
            h, k = e * np.cos(w), e * np.sin(w)
        if not np.isfinite(h + k).all():
            raise ValueError("missing prior")
        ok = np.hypot(h, k) < 1
        out.append(np.column_stack((h[ok], k[ok])))
    return np.concatenate(out)[:n]


def physical_curve(row, t, theta, hk, ld, nodes):
    rho, b, r = theta
    h, k = hk
    e = np.hypot(h, k)
    a = scaled_axis(rho, row["NEA_PERIOD"])
    if not (0 <= e < 1 and 0 < r < 1 and 0 <= b < 1 + r < a * (1 - e)):
        raise ValueError("invalid transit or periastron")
    ci = b * (1 + k) / (a * (1 - e * e))
    if ci >= 1:
        raise ValueError("invalid inclination")
    p = batman.TransitParams()
    p.t0 = 0.0
    p.per = row["NEA_PERIOD"]
    p.rp = r
    p.a = a
    p.inc = np.degrees(np.arccos(ci))
    p.ecc = e
    p.w = np.degrees(np.arctan2(k, h))
    p.limb_dark = "nonlinear" if len(ld) == 3 else "quadratic"
    p.u = ([0.0] + list(ld)) if len(ld) == 3 else list(ld)
    if len(ld) == 3:
        c2, c3, c4 = ld
        # Monotone positive I(mu): test endpoints and interior extremum of dI/dmu in sqrt(mu).
        points = [0, 1] + ([np.clip(-1.5 * c3 / (4 * c4), 0, 1)] if c4 else [])
        if sum(ld) >= 1 or min(c2 + 1.5 * c3 * x + 2 * c4 * x * x for x in points) < 0:
            raise ValueError("unphysical limb profile")
    elif not (len(ld) == 2 and ld[0] >= 0 and sum(ld) < 1 and ld[0] + 2 * ld[1] >= 0):
        raise ValueError("unphysical quadratic limb profile")
    exp = detrend.CAD[row["USE_CADENCE"]]
    return batman.TransitModel(
        p,
        np.ascontiguousarray(t, dtype=float),
        supersample_factor=nodes,
        exp_time=exp * (1 - 1 / nodes),
    ).light_curve(p)


def inject(row, data, theta, hk, ld, rng, empirical=False, trend=True):
    """Retained-window conditional injection. Preserve rejected segments and dynamical flags."""
    if row["KOI"] == "KOI-7430.01" and not empirical:
        raise ValueError("correlated noise requires separate validation")
    epoch = data["EPOCH"]
    cadence = row["USE_CADENCE"]
    model = physical_curve(row, data["DT"], theta, hk, ld, 5 if cadence == "SC" else 25)
    groups = np.split(np.arange(len(epoch)), np.flatnonzero(np.diff(epoch)) + 1)
    # Resample complete baseline shapes, recentered at zero phase, within this KOI.
    result = []
    for i in groups:
        t = data["DT"][i]
        j = groups[rng.integers(len(groups))]
        x = data["DT"][j]
        base = (
            np.interp(t, x, data["TREND"][j]) / np.interp(0, x, data["TREND"][j])
            if trend
            else np.ones(len(i))
        )
        err = data["FLUX_ERR"][i]
        noise = rng.normal(size=len(i))
        if empirical:
            ok = (data["FLAG"][j] == 0) & ~data["IN_TRANSIT"][j]
            # Moving-block bootstrap with breaks at flags and cadence gaps.
            idx = np.flatnonzero(ok)
            breaks = (np.diff(idx) != 1) | (
                np.diff(x[idx]) > 1.5 * detrend.CAD[cadence]
            )
            chunks = np.split(idx, np.flatnonzero(breaks) + 1)
            chunks = [c for c in chunks if len(c) > 0]
            if not chunks:
                raise ValueError("No clean OOT donor cadences")
            width = min(16, max(map(len, chunks)))
            chunks = [c for c in chunks if len(c) >= width]
            z = (data["FLUX_DET"][j] - 1) / data["FLUX_DET_ERR"][j]
            starts = np.concatenate([c[: len(c) - width + 1] for c in chunks])
            noise = z[
                rng.choice(starts, int(np.ceil(len(i) / width)))[:, None]
                + np.arange(width)
            ].ravel()[: len(i)] - np.mean(z[ok])
        flux = model[i] * base + err * noise
        seg = detrend.process_segment(
            t,
            flux,
            err,
            row["T_HALF"],
            row["T_OOT"],
            cadence,
            (data["FLAG"][i] & 4) != 0,
        )
        result.append(
            dict(
                **seg,
                DT=t,
                TIME=data["TIME"][i],
                EPOCH=epoch[i],
                INPUT_FLUX=flux,
                BASELINE=base,
                MODEL=model[i],
            )
        )
    return result


def controlled():
    OUT.mkdir(exist_ok=True)
    r, d = load("KOI-97.01")
    cat = next(
        x
        for x in rows(ROOT / "data/metadata/CUMULATIVE.csv")
        if x["kepoi_name"] == "K00097.01"
    )
    ld = [float(cat["koi_ldm_coeff1"]), float(cat["koi_ldm_coeff2"])]
    edges = np.linspace(-r["T_HALF"], r["T_HALF"], 61)
    grid = []
    weights = []
    flux = []
    err = []
    for l, u in zip(edges[:-1], edges[1:]):
        i = np.flatnonzero((d["FLAG"] == 0) & (d["DT"] >= l) & (d["DT"] < u))
        i = i[np.argsort(d["DT"][i])]
        w = d["FLUX_DET_ERR"][i].astype(float) ** -2
        parts = np.array_split(np.arange(len(i)), 8)
        grid.append([np.average(d["DT"][i[k]], weights=w[k]) for k in parts])
        weights.append([w[k].sum() / w.sum() for k in parts])
        flux.append(np.average(d["FLUX_DET"][i], weights=w))
        err.append(1 / np.sqrt(w.sum()))
    path = OUT / "folded.npz"
    np.savez(
        path,
        phase=(edges[1:] + edges[:-1]) / 2,
        grid=grid,
        weights=weights,
        flux=flux,
        error=err,
        ld=ld,
        cadence=detrend.CAD["SC"],
        subsamples=5,
        period=r["NEA_PERIOD"],
        t0=r["NEA_T0_BKJD"],
    )
    return Simulator(path)


if __name__ == "__main__":
    from pilot import main

    main(controlled(), OUT, published_file=None)


def sample_physical(row, rng):
    """Illustrative bounded giant-planet prior; use only on appropriate targets."""
    while True:
        theta = rng.uniform(LOW, HIGH)
        hk = eccentricity(row, rng, 1)[0]
        if (
            scaled_axis(theta[0], row["NEA_PERIOD"]) * (1 - np.linalg.norm(hk))
            > 1 + theta[2]
        ):
            break
    # Positive mixture of mu, mu^1.5 and mu^2, and a constant intensity.
    # A restricted smooth monotone family, not the published alpha-space prior.
    coeff = rng.dirichlet(np.ones(4))[1:]
    return theta, hk, coeff
