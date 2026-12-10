"""Diagnose nested references, estimate tail mass, compare with frozen R1 networks."""

import argparse
import json

import emcee
import numpy as np
import pandas as pd
from scipy.stats import norm
from koi97_ablate import diagnostics
from koi97_bench_compare import comparisons, reference
from koi97_density_scan import OUT, CASES, OLD, MEDIUM, WIDE, SEEDS, Projection, batch
from koi97_expanded import physical_samples
from koi97_models import Transit

TOL = 1.01
MIN_ESS = 400
# Operational flags for this stress test, set before examining the comparisons.
SW_EXCESS = 0.20
DENSITY_SHIFT = 0.30


def latest(name, family):
    paths = sorted(
        OUT.glob(f"{name}_{family}*.json"),
        key=lambda p: int(p.stem.split(f"_{family}")[-1]),
    )
    if not paths:
        return None
    info = json.loads(paths[-1].read_text())
    return np.load(paths[-1].with_suffix(".npz"))["v"], info, paths[-1].stem


def physical(s, chain):
    return physical_samples(s.row, chain.reshape(-1, 9)).reshape(chain.shape)


def conditioned(chain, mask):
    # Trace chains on the old box are samples from the conditional target.
    # Align equal prefix lengths for split-Rhat and the existing block bootstrap.
    parts = [c[m] for c, m in zip(chain, mask)]
    n = min(map(len, parts))
    if n < 80:
        return None
    return np.stack([a[:n] for a in parts])


def check(p):
    if p is None:
        return False, np.inf, 0.0
    r, e = diagnostics(p)
    return bool(max(r) <= TOL and min(e) >= MIN_ESS), max(r), min(e)


def reference_info(s, name):
    wide = latest(name, "wide")
    if wide is None:
        return None
    v, info, src = wide
    p = physical(s, v)
    lr = np.log10(p[:, :, 0])
    inside = (lr >= OLD[0]) & (lr <= OLD[1])
    cropped = conditioned(p, inside)
    ok, r, e = check(cropped)
    narrow = latest(name, "old")
    if name == "real":
        oldv, oldinfo, tag = reference("R1", "real")
        narrow = (oldv[:, :, :9], oldinfo, tag)
    if narrow:
        oldv, oldinfo, tag = narrow
        narrowp = physical(s, oldv)
        match, rr, ee = check(narrowp)
    else:
        narrowp, tag, match, rr, ee = cropped, src + " within old box", ok, r, e
    return dict(
        v=v,
        p=p,
        lr=lr,
        inside=inside,
        info=info,
        src=src,
        cropped=cropped,
        nested_rhat=r,
        nested_ess=e,
        matched=narrowp,
        tag=tag,
        match=match,
        rr=rr,
        ee=ee,
    )


def tail(mask, density_ess):
    rate = mask.mean()
    if 0 < rate < 1:
        y = mask.astype(float)
        var = np.var(y, axis=1) > 0
        tau = (
            emcee.autocorr.integrated_time(
                y[var].T, has_walkers=True, quiet=True, tol=0
            )[0]
            if var.any()
            else mask.size
        )
        # Batch means also reflect between-chain differences.
        batches = y.reshape(len(y), 8, -1).mean(axis=2).ravel()
        se = batches.std(ddof=1) / np.sqrt(len(batches))
        neff = min(
            mask.size / max(1, tau), rate * (1 - rate) / max(se * se, 1e-15), mask.size
        )
        z = norm.ppf(0.975)
        d = 1 + z * z / neff
        center = (rate + z * z / (2 * neff)) / d
        half = z * np.sqrt(rate * (1 - rate) / neff + z * z / (4 * neff**2)) / d
        return rate, max(0, center - half), min(1, center + half), neff, int(mask.sum())
    # Unseen tail mixing is unknowable from an empty indicator. One-sided
    # resolution proxy only, using density ESS; never a guaranteed upper bound.
    limit = -np.expm1(np.log(0.05) / density_ess)
    return (
        rate,
        0.0 if rate == 0 else 1 - limit,
        limit if rate == 0 else 1.0,
        density_ess,
        int(mask.sum()),
    )


def problems(s):
    for name in CASES:
        a = reference_info(s, name)
        if not a:
            print(name, "pending")
        elif not a["info"]["passed"] or not a["match"]:
            print(
                name,
                "wide" if not a["info"]["passed"] else "old",
                "nested",
                round(a["nested_rhat"], 4),
                round(a["nested_ess"]),
            )


def evaluate(s, names):
    s.raw.transit.density_bounds = WIDE
    grid = Transit(s.row, np.array([-0.20, -0.17, 0.17, 0.20]))
    grid.density_bounds = WIDE
    rows, metrics, scan = [], [], []
    for name in names:
        a = reference_info(s, name)
        if not a:
            raise ValueError("Missing " + name)
        lr = a["lr"]
        w = a["p"]
        ess = a["info"]["ess"][0]
        row = dict(
            case=name,
            side=name[:5] if name != "real" else "real",
            wide_ref=a["src"],
            old_ref=a["tag"],
            max_rhat=max(a["info"]["rhat"]),
            min_ess=min(a["info"]["ess"]),
            rho_ess=ess,
            wide_pass=a["info"]["passed"],
            old_pass=a["match"],
            old_max_rhat=a["rr"],
            old_min_ess=a["ee"],
            nested_rhat=a["nested_rhat"],
            nested_ess=a["nested_ess"],
            old_min_count=min(a["inside"].sum(1)),
            old_count=a["inside"].sum(),
        )
        for key, mask in [
            ("lower", lr < OLD[0]),
            ("upper", lr > OLD[1]),
            ("outer", (lr < MEDIUM[0]) | (lr > MEDIUM[1])),
        ]:
            result = tail(mask, ess)
            for col, val in zip(("mass", "lo", "hi", "ess", "hits"), result):
                row[f"{key}_{col}"] = val
        for i, (low, high) in enumerate(
            (OLD, (2.0, 3.5), (1.9, 3.6), MEDIUM, (1.65, 3.85), WIDE)
        ):
            m = (lr >= low) & (lr <= high)
            q = (
                np.quantile(w[:, :, 0][m], [0.16, 0.5, 0.84])
                if m.any()
                else [np.nan] * 3
            )
            scan.append(
                dict(
                    case=name,
                    low=low,
                    high=high,
                    low_mass=(lr < low).mean(),
                    high_mass=(lr > high).mean(),
                    density16=q[0],
                    density50=q[1],
                    density84=q[2],
                )
            )
        kde = a["v"][:, :, 0]
        row.update(apparent_min=kde.min(), apparent_max=kde.max())
        # Geometry check at both edges of the summary and the continuum calibration.
        edge = np.array(
            [grid.evaluate(s.raw.names, v) for v in a["v"][:, ::24].reshape(-1, 9)]
        )
        deficit = 1 - edge
        row.update(
            max_grid_edge_ppm=1e6 * deficit[:, 1:3].max(),
            max_oot_edge_ppm=1e6 * deficit[:, [0, 3]].max(),
        )
        for label, values in (
            ("wide", w[:, :, 0].ravel()),
            ("nested", w[:, :, 0][a["inside"]]),
            (
                "old",
                a["matched"][:, :, 0].ravel()
                if a["matched"] is not None
                else np.array([np.nan]),
            ),
        ):
            for c, val in zip((16, 50, 84), np.quantile(values, [0.16, 0.5, 0.84])):
                row[f"{label}_density{c}"] = val
        rows.append(row)
        if not (row["wide_pass"] and row["old_pass"]):
            continue
        p = a["matched"]
        floor = comparisons(p[:2], p[2:], 90267)
        row["split_sw"] = floor["sw"]
        if a["cropped"] is not None and "within" not in a["tag"]:
            row["nested_vs_old_sw"] = comparisons(p, a["cropped"], 90267)["sw"]
        with np.load(OUT / f"{name}_neural.npz") as d:
            for arch in ("MDN", "NSF"):
                for seed in SEEDS:
                    posterior = physical_samples(s.row, d[f"{arch}_corrected_{seed}"])
                    m = comparisons(p, posterior, 90267)
                    metrics.append(
                        dict(
                            case=name,
                            arch=arch,
                            seed=seed,
                            **m,
                            excess_sw=m["sw"] - floor["sw"],
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "masses.csv", index=False)
    pd.DataFrame(metrics).to_csv(OUT / "network_errors.csv", index=False)
    pd.DataFrame(scan).to_csv(OUT / "box_scan.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["problems", "evaluate", "repair"])
    p.add_argument("names", nargs="*")
    a = p.parse_args()
    s = Projection("R1")
    if a.stage == "evaluate":
        evaluate(s, a.names or CASES)
    elif a.stage == "repair":
        names = a.names or CASES
        for family in ("wide", "old"):
            for steps in (3200, 6400, 12800):
                issues = []
                for name in names:
                    x = reference_info(s, name)
                    if x is None:
                        raise ValueError("Missing initial broad chain: " + name)
                    if not (x["info"]["passed"] if family == "wide" else x["match"]):
                        issues.append(name)
                if not issues:
                    break
                batch(issues, family, steps, 5)
        if any(
            not (r["match"] and r["info"]["passed"])
            for r in (reference_info(s, n) for n in names)
        ):
            raise RuntimeError("Unconverged chains; inspect case diagnostics")
    else:
        problems(s)
