"""KOI-929.01 event ablations, likelihood comparisons and physical-prior sensitivity."""

import numpy as np
from astropy.io import fits
import batman, emcee
from scipy.optimize import least_squares
from archive import ROOT, rows, write
from photometry import baseline, offset, bkjd
from model import Simulator, scaled_axis, LOW, HIGH

OUT = ROOT / "results/followup"
DATA = ROOT / "data/processed"


def events():
    d = np.load(DATA / "folded.npz")
    dt = float(d["cadence"])
    half = 1.1 * 4.301 / 48 + dt
    results = []
    for path in sorted((ROOT / "data/raw/9141746").glob("*.fits")):
        with fits.open(path) as hd:
            q = hd[0].header["QUARTER"]
            a = hd[1].data
            t = bkjd(hd[1].header, a["TIME"])
            f = a["SAP_FLUX"].astype(float)
            e = a["SAP_FLUX_ERR"].astype(float)
            valid = np.isfinite(t + f + e) & (e > 0)
            clean = a["SAP_QUALITY"] == 0
            companion = abs(offset(t, 132.1455, 2.85188338)) > 2.666 / 48 + dt
            for ev in rows(ROOT / "results/data_quality/events.csv"):
                if int(ev["quarter"]) != q:
                    continue
                x = t - float(ev["center_bkjd"])
                rec = {"epoch": ev["epoch"], "quarter": q}
                for label, mask in [
                    ("finite", valid),
                    ("quality", valid & clean),
                    ("companion_only", valid & companion),
                    ("both", valid & clean & companion),
                    ("pilot", valid & clean & companion),
                ]:
                    i = np.flatnonzero(mask & (abs(x) < half * (1 + np.sqrt(10))))
                    s = x[i]
                    oot = abs(s) > half
                    if label == "pilot" and oot.sum() >= 6:
                        _, trend = baseline(s, f[i], e[i], oot)
                        res = (f[i] - trend) / e[i]
                        scale = max(
                            1, 1.4826 * np.median(abs(res[oot] - np.median(res[oot])))
                        )
                        s = s[
                            (~oot | (abs(res) < 4 * scale)) & (oot | (res < 4 * scale))
                        ]
                    reasons = []
                    for side in (s[s < -half], s[s > half]):
                        if len(side) < 3:
                            reasons.append("baseline_count")
                        elif np.ptp(side) < 2 * dt:
                            reasons.append("baseline_span")
                        elif min(abs(side)) > half + 2 * dt:
                            reasons.append("adjacent_gap")
                    if sum(abs(s) < 4.301 / 48) < 3:
                        reasons.append("in_transit_count")
                    rec[label] = " | ".join(sorted(set(reasons))) or "keep"
                assert (rec["pilot"] == "keep") == (ev["accepted"] == "True")
                results.append(rec)
    write(OUT / "event_ablation.csv", results)


def comparisons(data_dir=DATA, output=OUT):
    s = Simulator(data_dir / "folded.npz")
    a = np.genfromtxt(data_dir / "segments.csv.gz", delimiter=",", names=True)
    dt = float(np.load(data_dir / "folded.npz")["cadence"])
    p = s.p
    model = batman.TransitModel(
        p, a["phase_days"].copy(), exp_time=dt * 16 / 17, supersample_factor=17
    )
    groups = []
    for n in np.unique(a["epoch"]):
        i = np.flatnonzero(a["epoch"] == n)
        x = a["phase_days"][i]
        deg = int(a["degree"][i[0]])
        groups.append(
            (
                i,
                np.polynomial.polynomial.polyvander(x / max(abs(x)), deg)
                / a["sap_err"][i, None],
            )
        )

    def residual(t, mode):
        s.curve(t)
        if mode == "folded":
            return (s.curve(t) - s.flux) / s.error
        m = model.light_curve(p)
        if mode.startswith("unbinned_fixed"):
            res = (a["norm"] - m) / a["norm_err"]
            return res[abs(a["phase_days"]) < 0.18] if mode.endswith("core") else res
        y = a["sap"] / a["sap_err"]
        out = y.copy()
        for i, design in groups:
            X = design * m[i, None]
            out[i] -= X @ np.linalg.lstsq(X, y[i], rcond=None)[0]
        return out

    result = []
    for mode in ["folded", "unbinned_fixed_core", "unbinned_fixed", "unbinned_profile"]:
        fit = least_squares(
            residual, (LOW + HIGH) / 2, args=(mode,), bounds=(LOW, HIGH)
        )
        err = np.sqrt(np.linalg.inv(fit.jac.T @ fit.jac)[0, 0])
        result.append(
            dict(
                mode=mode,
                rho=10 ** fit.x[0],
                b=fit.x[1],
                radius_ratio=fit.x[2],
                local_sigma_logrho=err,
                chi2=sum(fit.fun**2),
                n=len(fit.fun),
                baseline_coefficients=sum(X.shape[1] for _, X in groups),
            )
        )
    write(output / "likelihood.csv", result)


def expanded():
    s = Simulator()
    p = s.p
    ld = list(p.u)
    result = []
    rng = np.random.default_rng(992)
    np.random.seed(993)
    for dim in [5, 7]:

        def logp(t):
            rho, b, r, h, k = t[:5]
            ecc = np.hypot(h, k)
            if np.any(t[:3] <= LOW) or np.any(t[:3] >= HIGH) or ecc >= 1:
                return -np.inf
            axis = scaled_axis(rho, p.per)
            cosi = b * (1 + k) / (axis * (1 - ecc**2))
            if cosi >= 1 or axis * (1 - ecc) <= 1 + r:
                return -np.inf
            if dim == 7:
                q1, q2 = t[5:]
                if not (0 < q1 < 1 and 0 < q2 < 1):
                    return -np.inf
                p.u = [2 * np.sqrt(q1) * q2, np.sqrt(q1) * (1 - 2 * q2)]
            else:
                p.u = ld
            p.a = axis
            p.inc = np.degrees(np.arccos(cosi))
            p.rp = r
            p.ecc = ecc
            p.w = np.degrees(np.arctan2(k, h))
            curve = (s.model.light_curve(p).reshape(s.grid.shape) * s.weights).sum(
                axis=1
            )
            return -0.5 * (
                np.sum(((curve - s.flux) / s.error) ** 2)
                + ((h - 0.00446) / 0.03379) ** 2
                + ((k + 0.00002) / 0.046575) ** 2
            )

        start = [2.66, 0.62, 0.081, 0.00446, -0.00002] + (
            [sum(ld) ** 2, ld[0] / (2 * sum(ld))] if dim == 7 else []
        )
        sampler = emcee.EnsembleSampler(32, dim, logp)
        sampler.run_mcmc(start + rng.normal(0, 0.0005, (32, dim)), 2500)
        samples = sampler.get_chain(discard=600, thin=8, flat=True)
        np.savez_compressed(OUT / f"folded_{dim}d.npz", samples=samples)
        lo, med, hi = np.quantile(10 ** samples[:, 0], [0.16, 0.5, 0.84])
        result.append(
            dict(
                dim=dim,
                p16=lo,
                p50=med,
                p84=hi,
                max_tau=max(sampler.get_autocorr_time(tol=0)),
                steps=2500,
                acceptance=np.mean(sampler.acceptance_fraction),
            )
        )
    write(OUT / "expanded.csv", result)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    events()
    comparisons()
    from photometry import run

    variant = OUT / "companion_gap"
    run(True, variant, variant)
    comparisons(variant, variant)
    expanded()
