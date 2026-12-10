"""Triangular orbital coordinates conditional on the sampled apparent log density."""

import numpy as np
from scipy.special import ndtr, ndtri_exp
from scipy.stats import truncnorm, norm


def component(row, name, z):
    return row[name] + z * np.where(
        z >= 0, abs(row[name + "_EUP"]), abs(row[name + "_ELO"])
    )


def apparent_limits(s, zh):
    h = component(s.row, "ECOSW", zh)

    def shift(zk):
        k = component(s.row, "ESINW", zk)
        return 3 * np.log10((1 + k) / np.sqrt(1 - h * h - k * k))

    lo, hi = s.raw.transit.density_bounds
    return np.maximum(s.raw.lo[0], lo + shift(-12)), np.minimum(
        s.raw.hi[0], hi + shift(12)
    )


def eclipse_limits(s, apparent, zh):
    h = component(s.row, "ECOSW", zh)

    def inverse(log_ratio):
        g = 10 ** (log_ratio / 3)
        # Intersect with the finite component support before inversion.
        kl = component(s.row, "ESINW", -12)
        ku = component(s.row, "ESINW", 12)
        g = np.clip(
            g,
            (1 + kl) / np.sqrt(1 - h * h - kl * kl),
            (1 + ku) / np.sqrt(1 - h * h - ku * ku),
        )
        k = (g * np.sqrt(g * g - (1 + g * g) * h * h) - 1) / (1 + g * g)
        delta = k - s.row["ESINW"]
        return np.clip(
            delta
            / np.where(delta >= 0, abs(s.row["ESINW_EUP"]), abs(s.row["ESINW_ELO"])),
            -12,
            12,
        )

    lo, hi = s.raw.transit.density_bounds
    return inverse(apparent - hi), inverse(apparent - lo)


def orbital_encode(s, apparent, zh, zk):
    lower, upper = eclipse_limits(s, apparent, zh)
    scale = s.eclipse_scale
    lower, upper, zk = lower / scale, upper / scale, zk / scale
    lc = truncnorm.logcdf(zk, lower, upper)
    ls = truncnorm.logsf(zk, lower, upper)
    z = np.where(lc < ls, ndtri_exp(lc), -ndtri_exp(ls))
    return z, truncnorm.logpdf(zk, lower, upper) - norm.logpdf(z) - np.log(scale)


def orbital_decode(s, apparent, zh, z):
    lower, upper = eclipse_limits(s, apparent, zh)
    scale = s.eclipse_scale
    lower, upper, z = np.broadcast_arrays(lower / scale, upper / scale, z)
    if np.any(upper < lower - 1e-12):
        raise ValueError("inverted orbital interval")
    tail = ndtr(-np.abs(z))
    # At the representable apparent-density endpoint the two inverse orbital
    # bounds can coincide. The limiting conditional quantile is that endpoint.
    distinct = upper > lower
    result = lower.copy()
    result[distinct] = np.where(
        z[distinct] < 0,
        truncnorm.ppf(tail[distinct], lower[distinct], upper[distinct]),
        truncnorm.isf(tail[distinct], lower[distinct], upper[distinct]),
    )
    return scale * result
