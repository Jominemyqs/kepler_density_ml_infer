"""Per-segment cleaning and detrending, identical to scripts/preprocess.py.

Use this on SIMULATED segments so that training data go through exactly the same
processing as the real data in Kepler_69KOI_transit_segments.fits.

    from detrend import process_segment, windows
    t_half, t_oot = windows(t14_days)
    out = process_segment(dt, flux, flux_err, t_half, t_oot)
    out["FLUX_DET"], out["FLAG"], out["POLY_ORDER"], out["KEPT"] ...

Not included here (they act on all segments of a KOI at once, see preprocess.py):
in-transit upward-outlier flagging (FLAG bit 2) and masking of other planets (FLAG bit 4).
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

T_LC = 29.4244 / 1440.0                       # long-cadence exposure [d]
CAD = {"LC": T_LC, "SC": 58.8488 / 86400.0}   # exposure (= cadence) [d]
FLAG_OOT_OUTLIER, FLAG_IN_OUTLIER, FLAG_OTHER_PLANET = 1, 2, 4


def windows(t14):
    """Half-width of the in-transit window and of the full analysis window [d]."""
    t_half = 1.1 * (t14 / 2 + T_LC)
    return t_half, np.sqrt(10) * t_half


def runmed(y, w=21):
    if len(y) < w:
        return np.full(len(y), np.median(y))
    p = w // 2
    return np.median(sliding_window_view(np.pad(y, p, mode="edge"), w), axis=1)


def mad_sigma(x):
    return 1.4826 * np.median(np.abs(x - np.median(x))) if len(x) else np.nan


def fit_trend(x, y, e, xall):
    """Weighted polynomial of order 0-3, order chosen by BIC = chi2 + k ln n."""
    best = None
    for k in range(1, 5):                     # k = order + 1 parameters
        if len(x) <= k + 1:
            break
        A = np.vander(x, k)
        c, *_ = np.linalg.lstsq(A / e[:, None], y / e, rcond=None)
        chi2 = np.sum(((y - A @ c) / e) ** 2)
        bic = chi2 + k * np.log(len(x))
        if best is None or bic < best[0]:
            best = (bic, k - 1, c)
    _, order, c = best
    return np.polyval(c, xall), order


def process_segment(dt, flux, flux_err, t_half, t_oot, cad="LC", other=None):
    """One transit window. dt = time from predicted mid-transit [d], |dt| < t_oot.

    Returns dict with FLUX (normalised by OOT median), FLUX_ERR, TREND, FLUX_DET, FLUX_DET_ERR,
    IN_TRANSIT, FLAG, POLY_ORDER, KEPT, REASON, OOT_STD_PPM (same meaning as in the FITS file).
    """
    dt, sf, se = (np.asarray(a, float) for a in (dt, flux, flux_err))
    other = np.zeros(len(dt), bool) if other is None else np.asarray(other, bool)
    intr = np.abs(dt) < t_half
    flag = np.where(other, FLAG_OTHER_PLANET, 0).astype(np.int16)
    oot = ~intr & ~other
    out = dict(IN_TRANSIT=intr, POLY_ORDER=-1, KEPT=False, OOT_STD_PPM=np.nan)
    if oot.sum() < 3:
        out.update(FLUX=sf, FLUX_ERR=se, FLAG=flag, REASON="too_few_oot")
        return out
    med = np.median(sf[oot])
    sf, se = sf / med, se / med
    res = sf[oot] - runmed(sf[oot])
    flag[np.where(oot)[0][np.abs(res) > 3 * mad_sigma(res)]] |= FLAG_OOT_OUTLIER
    use = oot & (flag == 0)
    left, right = use & (dt < 0), use & (dt > 0)
    reason = ""
    if left.sum() < 3 or right.sum() < 3:
        reason = "too_few_oot"
    elif np.ptp(dt[left]) < 2 * T_LC or np.ptp(dt[right]) < 2 * T_LC:
        reason = "oot_span_short"
    elif intr.sum() < 0.5 * (2 * t_half / CAD[cad]):
        reason = "in_transit_gap"
    out.update(FLUX=sf, FLUX_ERR=se, FLAG=flag, REASON=reason or "kept")
    if reason:
        return out
    trend, order = fit_trend(dt[use] / t_oot, sf[use], se[use], dt / t_oot)
    det = sf / trend
    out.update(TREND=trend, FLUX_DET=det, FLUX_DET_ERR=se / trend, POLY_ORDER=order, KEPT=True,
               OOT_STD_PPM=np.std(det[use]) * 1e6)
    return out
