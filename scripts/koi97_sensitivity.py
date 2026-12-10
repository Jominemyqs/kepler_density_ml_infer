"""Whole-event noise and quarter-depth checks with the free quadratic limb law."""

import numpy as np
import pandas as pd
from koi97_events import DEST, Events, binned, write_json
from koi97_models import Fold, Individual, Transit, event_design, profile
from scipy.optimize import least_squares
from scipy.stats import spearmanr


def quarter_depth(obs, rng):
    q = np.array([obs.quarter(e) for e in obs.epochs])
    quarters = np.unique(q)
    # Two disjoint test folds, alternating in time independently within each quarter.
    parity = np.zeros(len(q), int)
    for k in quarters:
        parity[q == k] = np.arange(np.sum(q == k)) % 2
    records = []
    for split in (0, 1):
        train = []
        test = []
        for k in quarters:
            train.append(
                Fold(
                    obs,
                    "B1",
                    event_design(obs, obs.epochs[(q == k) & (parity != split)]),
                )
            )
            test.append(
                Fold(
                    obs,
                    "B1",
                    event_design(obs, obs.epochs[(q == k) & (parity == split)]),
                )
            )

        def residual(x, models, variable):
            scale = np.r_[x[5:], -x[5:].sum()] if variable else np.zeros(len(quarters))
            return [
                (m.y - (1 + (1 + a) * (m.predict(x[:5]) - 1))) / m.s
                for a, m in zip(scale, models)
            ]

        for variable in [False, True]:
            model = train[0]
            lo, hi = model.lo, model.hi
            start = model.start
            if variable:
                lo, hi = np.r_[lo, [-0.1] * 5], np.r_[hi, [0.1] * 5]
                start = np.r_[start, np.zeros(5)]
            opt = least_squares(
                lambda x, train=train, variable=variable: np.concatenate(
                    residual(x, train, variable)
                ),
                start,
                bounds=(lo, hi),
                x_scale="jac",
            )
            shifts = np.r_[opt.x[5:], -opt.x[5:].sum()] if variable else np.zeros(6)
            for k, a, z in zip(quarters, shifts, residual(opt.x, test, variable)):
                records.append(
                    {
                        "test_parity": split,
                        "relative_depth": variable,
                        "quarter": k,
                        "trained_depth_fraction": a,
                        "test_chi2": z @ z,
                    }
                )
    pd.DataFrame(records).to_csv(DEST / "quarter_depth_test.csv", index=False)


def main():
    obs = Events()
    rng = np.random.default_rng(897)
    model = Fold(obs, "B1")
    fit = model.fit()
    group = []
    se = []
    records = []
    full_pred = model.predict(fit.x)
    for epoch, d in obs.groups():
        clean = d["FLAG"] == 0
        t = d["DT"][clean]
        s = d["FLUX_DET_ERR"][clean]
        transit = Transit(obs.row, t).evaluate(model.names, fit.x)
        residual = d["FLUX_DET"][clean] - transit
        y, err, _ = binned(t, residual, s, obs.edges)
        group.append(y)
        se.append(err)
        dz = (transit - 1) / s
        oot = abs(t) > obs.row["T_HALF"]
        # Persist event discrepancies inclusive of actual phase coverage.
        records.append(
            {
                "epoch": epoch,
                "quarter": obs.quarter(epoch),
                "depth_fraction": (residual / s) @ dz / (dz @ dz),
                "depth_se": 1 / np.sqrt(dz @ dz),
                "feature_ppm": y[47] * 1e6,
                "oot_z_sd": (residual[oot] / s[oot]).std(),
            }
        )
    group = np.nan_to_num(group)
    w = np.array(se) ** -2
    counts = rng.multinomial(len(w), np.full(len(w), 1 / len(w)), size=500)
    bootstrap = []
    for multiplicity in counts:
        total = multiplicity @ w
        model.y = full_pred + (multiplicity @ (group * w)) / total
        model.s = 1 / np.sqrt(total)
        bootstrap.append(model.fit(fit.x).x)
    bootstrap = np.array(bootstrap)
    df = pd.DataFrame(records)
    out = pd.read_csv(DEST / "events.csv")
    frac = out.egress_n.to_numpy() > 0
    corr = {}
    for key in ("order", "trend_center_ppm", "egress_n", "oot_z_sd", "epoch"):
        corr[key] = spearmanr(out.egress_ppm[frac], out[key][frac]).statistic
    qrows = []
    for q, frame in df.groupby("quarter"):
        a = frame.depth_fraction
        weights = frame.depth_se**-2
        qrows.append(
            {
                "quarter": q,
                "depth_fraction": np.average(a, weights=weights),
                "event_se": a.std() / np.sqrt(len(a)),
                "formal_se": weights.sum() ** -0.5,
            }
        )
    pd.DataFrame(qrows).to_csv(DEST / "quarter_depth.csv", index=False)
    np.savez(DEST / "event_bootstrap.npz", theta=bootstrap, columns=model.names)
    data = obs.data
    feature = 47
    left, right = obs.edges[feature : feature + 2]
    inside = (data["DT"] >= left) & (data["DT"] < right)
    # Exact time interpolation and raw WLS checks on the mode.
    individual = Individual(obs, "combined", True)
    best = individual.fit()
    direct = Transit(obs.row, individual.t).evaluate(individual.names, best.x)
    interp = individual.predict(best.x)
    z = individual.data_res(best.x)
    differences = []
    ortho = []
    for i in individual.blocks:
        qr, c = profile(
            individual.t[i],
            individual.y[i],
            individual.s[i],
            interp[i],
            obs.orders[int(individual.epoch[i[0]])],
            obs.row["T_OOT"],
        )
        differences.append(max(abs(qr - z[i])))
        X = (
            np.polynomial.polynomial.polyvander(
                individual.t[i] / obs.row["T_OOT"], len(c) - 1
            )
            * interp[i, None]
            / individual.s[i, None]
        )
        ortho.append(np.max(abs(X.T @ z[i]) / np.linalg.norm(X, axis=0)))
    fixed = Fold(obs, "A0")
    v = fixed.fit().x
    analytic = fixed.predict(v)
    numerical = Transit(obs.row, fixed.grid.ravel(), True, fac=0.006)
    p = numerical.p
    from model import scaled_axis

    p.a = scaled_axis(v[0], p.per)
    p.inc = np.degrees(np.arccos(v[1] / p.a))
    p.rp = v[2]
    u1, u2 = fixed.transit.p.u
    p.u = [0, u1 + 2 * u2, 0, -u2]
    nested = (numerical.model.light_curve(p).reshape(fixed.grid.shape) * fixed.w).sum(1)
    write_json(
        "sensitivity.json",
        {
            "free_ld_event_bootstrap_density": np.quantile(
                10 ** bootstrap[:, 0], [0.025, 0.16, 0.5, 0.84, 0.975]
            ),
            "feature_samples": int(inside.sum()),
            "all_masked_feature": int((inside & (data["FLAG"] != 0)).sum()),
            "feature_coverage_ratio": float(
                inside.sum() / (len(obs.epochs) * (right - left) * 86400 / 58.8488)
            ),
            "feature_spearman": corr,
            "profile_max_qr_residual_difference": max(differences),
            "profile_max_normalized_score": max(ortho),
            "max_interpolation_ppm": 1e6 * max(abs(direct - interp)),
            "rms_interpolation_ppm": 1e6 * np.sqrt(np.mean((direct - interp) ** 2)),
            "nested_law_max_ppm": max(abs(analytic - nested)) * 1e6,
        },
    )
    quarter_depth(obs, rng)


if __name__ == "__main__":
    main()
