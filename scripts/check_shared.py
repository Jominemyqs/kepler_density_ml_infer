"""Actual-time integration, end-to-end injection and trend-distribution diagnostics."""

import json
import numpy as np
from archive import write
from shared_segments import (
    load,
    physical_curve,
    inject,
    OUT,
    Simulator,
    sample_physical,
    scaled_axis,
)
from scipy.optimize import least_squares
from model import LOW, HIGH, G


def fold(t, f, e, edges):
    b = np.searchsorted(edges, t, side="right") - 1
    ok = (b >= 0) & (b < len(edges) - 1)
    w = e[ok].astype(float) ** -2
    return np.bincount(b[ok], f[ok] * w, minlength=60) / np.bincount(
        b[ok], w, minlength=60
    )


def run():
    s = Simulator(OUT / "folded.npz")
    rng = np.random.default_rng(197)
    truth = np.array([2.48, 0.45, 0.082])
    report = {}
    records = []
    for name in ["KOI-97.01", "KOI-929.01"]:
        row, d = load(name)
        ld = s.p.u
        ok = d["FLAG"] == 0
        t = d["DT"][ok]
        edges = np.linspace(-row["T_HALF"], row["T_HALF"], 61)
        n = 5 if row["USE_CADENCE"] == "SC" else 25
        args = (row, t, truth, [0, 0], ld)
        f = physical_curve(*args, n)
        fine = physical_curve(*args, 101)
        report[name + "_integration_max_ppm"] = float(max(abs(f - fine)) * 1e6)
        th, hk, coeff = sample_physical(row, rng)
        test = physical_curve(row, t[:256], th, hk, coeff, n)
        assert np.isfinite(test).all() and min(test) > 0 and max(test) <= 1.000001
        assert np.isclose(
            3
            * np.pi
            * scaled_axis(th[0], row["NEA_PERIOD"]) ** 3
            / (G * (86400 * row["NEA_PERIOD"]) ** 2),
            10 ** th[0],
        )
        if name != "KOI-97.01":
            continue
        exact = fold(t, fine, d["FLUX_DET_ERR"][ok], edges)
        report["max_fold_approx_sigma"] = max(abs(exact - s.curve(truth)) / s.error)
        report["median_bin_err_ppm"] = np.median(s.error) * 1e6
        for i in range(12):
            seed = int(rng.integers(2**31))
            for empirical, trend in [(False, False), (False, True), (True, True)]:
                segs = inject(
                    row,
                    d,
                    truth,
                    [0, 0],
                    ld,
                    np.random.default_rng(seed),
                    empirical,
                    trend,
                )
                kept = [v for v in segs if v["KEPT"]]

                def arr(k):
                    return np.concatenate([v[k][v["FLAG"] == 0] for v in kept])

                flux = fold(arr("DT"), arr("FLUX_DET"), arr("FLUX_DET_ERR"), edges)
                fit = least_squares(
                    lambda x: (s.curve(x) - flux) / s.error,
                    (LOW + HIGH) / 2,
                    bounds=(LOW, HIGH),
                )
                records.append(
                    dict(
                        trial=i,
                        empirical=empirical,
                        resampled_baseline=trend,
                        kept=len(kept),
                        rho_ratio=10 ** (fit.x[0] - truth[0]),
                        rms_ppm=np.std(flux - exact) * 1e6,
                    )
                )
                if i == 0 and trend and not empirical:
                    save = {
                        k: np.concatenate([v[k] for v in kept])
                        for k in (
                            "EPOCH",
                            "TIME",
                            "DT",
                            "FLAG",
                            "IN_TRANSIT",
                            "BASELINE",
                            "MODEL",
                            "INPUT_FLUX",
                            "FLUX_ERR",
                            "TREND",
                            "FLUX_DET",
                            "FLUX_DET_ERR",
                        )
                    }
                    np.savez_compressed(
                        OUT / "example_injection.npz", theta=truth, **save
                    )
    write(OUT / "injection_trials.csv", records)
    (OUT / "physical_checks.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
