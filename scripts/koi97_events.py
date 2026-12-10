"""Event-level checks on the archived pilot optimum, preserving all delivered masks."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from shared_segments import FILE, OUT, ROOT, Simulator, fits, load, physical_curve

DEST = ROOT / "results/koi97_model_diagnostics"
FOLD = OUT / "folded.npz"
LD = [0.3589, 0.2891]


def write_json(name, obj):
    (DEST / name).write_text(
        json.dumps(obj, indent=2, default=lambda x: np.asarray(x).tolist())
    )


def weighted(y, sigma):
    weights = sigma**-2
    return np.average(y, weights=weights), weights.sum() ** -0.5


class Events:
    def __init__(self):
        self.row, self.data = load("KOI-97.01")
        with fits.open(FILE) as hdus:
            seg = hdus["SEGMENTS"].data
            seg = seg[(seg["KOI"] == "KOI-97.01") & seg["USED"]]
            self.orders = dict(zip(seg["EPOCH"], seg["POLY_ORDER"]))
        meta = pd.read_csv(ROOT / "data/metadata/quarterly_metadata.csv")
        self.quarters = meta[
            (meta.star_id == self.row["KIC"])
            & (meta.targettype.str.strip() == "long cadence")
        ]
        self.epochs = np.unique(self.data["EPOCH"])
        self.edges = np.linspace(-self.row["T_HALF"], self.row["T_HALF"], 61)
        self.phase = (self.edges[1:] + self.edges[:-1]) / 2

    def quarter(self, epoch):
        center = self.row["NEA_T0_BKJD"] + epoch * self.row["NEA_PERIOD"]
        return int(
            self.quarters.loc[
                (self.quarters.start_time <= center)
                & (self.quarters.end_time >= center),
                "quarter",
            ].item()
        )

    def groups(self):
        d = self.data
        for epoch in self.epochs:
            selected = d["EPOCH"] == epoch
            yield epoch, {k: np.asarray(v[selected], dtype=float) for k, v in d.items()}


def binned(t, residual, sigma, edges):
    idx = np.searchsorted(edges, t, side="right") - 1
    ok = (idx >= 0) & (idx < len(edges) - 1)
    n = len(edges) - 1

    def add(v):
        return np.bincount(idx[ok], weights=v[ok], minlength=n)

    w = add(sigma**-2)
    with np.errstate(divide="ignore", invalid="ignore"):
        return add(residual / sigma**2) / w, w**-0.5, add(np.ones_like(t))


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    obs = Events()
    s = Simulator(FOLD)
    fit = least_squares(lambda v: (s.flux - s.curve(v)) / s.error, [2.4, 0.52, 0.081])
    feature = np.argmax(abs(fit.fun))
    rng = np.random.default_rng(9701)
    table, matrix, errors, counts = [], [], [], []
    for epoch, d in obs.groups():
        t = d["DT"]
        clean = d["FLAG"] == 0
        inside = d["IN_TRANSIT"].astype(bool)
        sigma = d["FLUX_DET_ERR"]

        def curve(at):
            return physical_curve(obs.row, at, fit.x, [0, 0], LD, 5)

        res = d["FLUX_DET"] - curve(t)
        z = res / sigma
        mean, se, count = binned(t[clean], res[clean], sigma[clean], obs.edges)
        matrix.append(mean)
        errors.append(se)
        counts.append(count)
        oot = clean & ~inside
        derivative = (curve(t - 1 / 86400) - curve(t + 1 / 86400)) / 2 / sigma
        precision = np.sum(derivative[clean] ** 2)
        record = {
            "epoch": epoch,
            "quarter": obs.quarter(epoch),
            "order": obs.orders[epoch],
            "n": clean.sum(),
            "flags": (~clean).sum(),
            "oot_z_sd": z[oot].std(),
            "shift_sec": z[clean] @ derivative[clean] / precision,
            "shift_se": precision**-0.5,
            "egress_ppm": 1e6 * mean[feature],
            "egress_se_ppm": 1e6 * se[feature],
            "egress_n": count[feature],
            "feature_flags": np.sum(
                ~clean & (t >= obs.edges[feature]) & (t < obs.edges[feature + 1])
            ),
            "trend_center_ppm": 1e6 * (np.interp(0, t, d["TREND"]) - 1),
        }
        breaks = (~oot[:-1]) | (~oot[1:]) | (np.diff(t) > 1.5 * 58.8488 / 86400)
        contiguous = np.r_[0, np.cumsum(breaks)]
        for lag in (1, 4, 16):
            adjacent = oot[:-lag] & (contiguous[:-lag] == contiguous[lag:])
            record[f"oot_acf{lag}"] = np.corrcoef(
                z[:-lag][adjacent], z[lag:][adjacent]
            )[0, 1]
        for name, mask in {
            "ingress": (t * 24 >= -2.5) & (t * 24 < -1.8),
            "center": abs(t * 24) < 1.5,
            "egress": (t * 24 > 1.8) & (t * 24 <= 2.5),
            "oot": oot,
        }.items():
            mask = mask & clean
            record[name + "_mean_ppm"] = (
                weighted(res[mask], sigma[mask])[0] * 1e6 if np.any(mask) else np.nan
            )
        table.append(record)
    df = pd.DataFrame(table)
    df.to_csv(DEST / "events.csv", index=False)
    R, E, N = np.array(matrix) * 1e6, np.array(errors) * 1e6, np.array(counts)
    W = E**-2

    def stack(sel):
        w = W[sel]
        rr = np.nan_to_num(R[sel])
        return (w * rr).sum(0) / w.sum(0)

    all_i = np.arange(len(df))
    boot = np.array([stack(rng.choice(all_i, len(df))) for _ in range(1000)])
    q = df.quarter.to_numpy()
    f, axes = plt.subplots(
        3, 1, figsize=(10, 11), layout="constrained", height_ratios=[2, 1, 1]
    )
    h = axes[0].pcolormesh(
        obs.edges * 24, np.arange(len(df) + 1), R, cmap="RdBu_r", vmin=-650, vmax=650
    )
    ticks = np.arange(0, len(df), 10)
    axes[0].set(
        yticks=ticks + 0.5,
        yticklabels=df.epoch.iloc[ticks],
        ylabel="Transit epoch (observed rows)",
    )
    f.colorbar(h, ax=axes[0], label="Residual (ppm)")
    x = obs.phase * 24
    quarter_rows = []
    for quarter in np.unique(q):
        idx = all_i[q == quarter]
        profile = stack(idx)
        band = np.std([stack(rng.choice(idx, len(idx))) for _ in range(400)], axis=0)
        (line,) = axes[1].plot(x, profile, label=f"Q{quarter}", lw=1)
        axes[1].fill_between(
            x, profile - band, profile + band, color=line.get_color(), alpha=0.12
        )
        quarter_rows.append(
            {
                "quarter": quarter,
                "events": len(idx),
                "feature_ppm": profile[feature],
                "event_se_ppm": band[feature],
                "oot_z_sd": df.oot_z_sd.iloc[idx].median(),
                "center_ppm": df.center_mean_ppm.iloc[idx].mean(),
            }
        )
    pd.DataFrame(quarter_rows).to_csv(DEST / "quarters.csv", index=False)
    m = stack(all_i)
    se = W.sum(0) ** -0.5
    axes[1].legend(ncol=6)
    axes[1].set_ylabel("Quarter residual (ppm)")
    axes[2].fill_between(
        x,
        m - boot.std(0),
        m + boot.std(0),
        alpha=0.35,
        label="Resampled whole-event SE",
    )
    axes[2].errorbar(x, m, yerr=se, fmt="k.", label="Formal within-event SE", ms=3)
    axes[2].set(xlabel="Hours from predicted midpoint", ylabel="Stacked residual (ppm)")
    axes[2].legend()
    for a in axes:
        a.axvline(x[feature], color=".4", lw=0.7, ls=":")
    f.savefig(DEST / "event_phase.png", dpi=155)
    plt.close(f)
    f, axes = plt.subplots(3, 1, figsize=(9, 7), layout="constrained")
    use = [
        np.nanargmin(abs(R[:, feature] - np.nanmedian(R[:, feature]))),
        np.nanargmax(abs(R[:, feature]) / E[:, feature]),
    ]
    for i, a in zip(use, axes[:2]):
        a.errorbar(x, R[i], yerr=E[i], fmt=".", label=f"Epoch {df.epoch[i]}, Q{q[i]}")
        a.plot(x, m, color="black", lw=1, label="Full stack")
        a.set_ylabel("Residual (ppm)")
        a.legend()
    axes[1].set_xlabel("Hours from predicted midpoint")
    axes[2].errorbar(df.epoch, df.shift_sec, yerr=df.shift_se, fmt=".", ms=3)
    axes[2].set(xlabel="Epoch", ylabel="Timing O−C (s)")
    f.savefig(DEST / "individual_timing.png", dpi=150)
    plt.close(f)
    X = (
        np.column_stack([np.ones(len(df)), df.epoch - df.epoch.mean()])
        / df.shift_se.to_numpy()[:, None]
    )
    y = df.shift_sec / df.shift_se
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    np.savez(
        DEST / "epoch_phase.npz",
        phase_day=obs.phase,
        epoch=df.epoch,
        residual_ppm=R,
        formal_error_ppm=E,
        counts=N,
        bootstrap_se_ppm=boot.std(0),
        stack_ppm=m,
    )
    write_json(
        "residuals.json",
        {
            "theta": fit.x,
            "feature_bin": int(feature),
            "feature_hour": x[feature],
            "feature_ppm": m[feature],
            "formal_se": se[feature],
            "event_se": boot[:, feature].std(),
            "negative": np.sum(R[:, feature] < 0),
            "positive": np.sum(R[:, feature] > 0),
            "covered": np.sum(N[:, feature] > 0),
            "leave_one_range": [
                min(stack(all_i[all_i != i])[feature] for i in all_i),
                max(stack(all_i[all_i != i])[feature] for i in all_i),
            ],
            "drop_top_oot_decile": stack(
                all_i[df.oot_z_sd <= df.oot_z_sd.quantile(0.9)]
            )[feature],
            "timing_intercept_slope": beta,
            "timing_se": np.sqrt(np.diag(np.linalg.inv(X.T @ X))),
            "timing_chi2": np.sum((y - X @ beta) ** 2),
            "timing_pivot": df.epoch.mean(),
            "median_noise": df.filter(regex="^oot_z_sd|^oot_acf").median().to_dict(),
            "feature_flags": df.feature_flags.sum(),
            "median_bin_error_ratio": np.median(boot.std(0) / se),
        },
    )


if __name__ == "__main__":
    main()
