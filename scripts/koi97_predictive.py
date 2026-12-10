"""Raw-window posterior predictive checks and integration over linear baselines."""

import json

import matplotlib.pyplot as plt
import numpy as np
from koi97_events import DEST, Events, binned, write_json
from koi97_models import Individual, physical
from scipy.special import logsumexp


def main():
    obs = Events()
    m = Individual(obs, "combined", True)
    stored = np.load(DEST / "combined_profile_chain.npz")
    chain = stored["chain"]
    rng = np.random.default_rng(9720)
    # Stratification across four independent chains; equal weight before reweighting.
    ix = np.linspace(0, chain.shape[1] - 1, 200, dtype=int)
    subset = chain[:, ix, :].reshape(-1, chain.shape[-1])
    penalty = 0.05**-2
    records = []

    def condition(shape, save=False):
        pred = m.predict(shape)
        mu = np.zeros(len(m.y)) if save else None
        logratio = 0.0
        blocks = []
        for i, basis in zip(m.blocks, m.bases):
            X = basis * pred[i, None]
            center = np.zeros(X.shape[1])
            center[0] = 1.0
            gram = X.T @ X
            precision = gram + np.eye(len(center)) * penalty
            delta = np.linalg.solve(precision, X.T @ (m.z[i] - X @ center))
            delta_prof = np.linalg.solve(gram, penalty * delta)
            logratio -= 0.5 * (
                delta_prof @ gram @ delta_prof
                + penalty * (delta @ delta)
                + np.linalg.slogdet(precision)[1]
            )
            if save:
                trend_coeff = center + delta
                mu[i] = (X @ trend_coeff) * m.s[i]
                blocks.append((X, gram))
        return logratio, pred, mu, blocks

    for p in subset:
        records.append(condition(p[:-1])[0])
    weights = np.exp(records - logsumexp(records))
    time = obs.phase * 24
    raw = obs.data
    good = raw["FLAG"] == 0
    # Compare profiles on the delivered once-normalized scale for display.
    trend = raw["TREND"][good].astype(float)
    flux = m.y / trend
    err = m.s / trend
    observed, fold_err, _ = binned(m.t, flux, err, obs.edges)
    curves = []
    replicates = []
    stats = []
    obs_stats = []
    oot = abs(m.t) > obs.row["T_HALF"]
    adj = (
        (m.epoch[1:] == m.epoch[:-1])
        & oot[1:]
        & oot[:-1]
        & (np.diff(m.t) < 1.5 * 58.8488 / 86400)
    )
    for index in rng.choice(len(subset), 220, p=weights):
        _, pred, mu, blocks = condition(subset[index, :-1], True)
        mean, _, _ = binned(m.t, mu / trend, err, obs.edges)
        white = rng.normal(size=len(pred))
        rep_noise = white.copy()
        residual = (m.y - mu) / m.s
        disp_obs = []
        disp_rep = []
        for i, (X, gram) in zip(m.blocks, blocks):
            # Project both observed and replicated residuals through the same fit.
            rep_noise[i] -= X @ np.linalg.solve(gram, X.T @ white[i])
            residual[i] -= X @ np.linalg.solve(gram, X.T @ residual[i])
            depth = (pred[i] - 1) / m.s[i]
            depth -= X @ np.linalg.solve(gram, X.T @ depth)
            depth /= np.linalg.norm(depth)
            disp_obs.append(depth @ residual[i])
            disp_rep.append(depth @ rep_noise[i])
        sim, _, _ = binned(m.t, rep_noise * err, err, obs.edges)
        obs_res, _, _ = binned(m.t, residual * err, err, obs.edges)

        def stats_for(z, profile, depths):
            return [
                np.sum((profile / fold_err) ** 2),
                max(abs(profile / fold_err)),
                np.std(depths, ddof=1),
                np.corrcoef(z[:-1][adj], z[1:][adj])[0, 1],
                np.std(z[oot]),
            ]

        stats.append(stats_for(rep_noise, sim, disp_rep))
        obs_stats.append(stats_for(residual, obs_res, disp_obs))
        curves.append(mean)
        replicates.append(mean + sim)
    stats = np.array(stats)
    obs_stats = np.array(obs_stats)
    s = np.argsort(subset[:, -1])
    summary = {
        "n_distinct_profile_states": len(np.unique(subset, axis=0)),
        "weight_ess": 1 / (weights @ weights),
        "max_min_weight_ratio": weights.max() / weights.min(),
        "marginal_density": np.interp(
            [0.025, 0.16, 0.5, 0.84, 0.975], np.cumsum(weights[s]), subset[s, -1]
        ),
        "profiled_subset_density": np.quantile(
            subset[:, -1], [0.025, 0.16, 0.5, 0.84, 0.975]
        ),
        "statistics": [
            "sum_squared_phase_z",
            "max_abs_phase_z",
            "event_depth_z_sd",
            "oot_lag1",
            "oot_z_sd",
        ],
        "observed_median": np.median(obs_stats, axis=0),
        "replicate_q025_median_q975": np.quantile(stats, [0.025, 0.5, 0.975], axis=0),
        "posterior_predictive_upper_fraction": np.mean(stats >= obs_stats, axis=0),
    }
    write_json("predictive.json", summary)
    np.savez_compressed(
        DEST / "predictive.npz",
        phase_day=obs.phase,
        mean=curves,
        replicate=replicates,
        observed=observed,
        observed_stats=obs_stats,
        rep_stats=stats,
        reference_subset=subset,
        marginal_weights=weights,
    )
    f, ax = plt.subplots(2, 1, figsize=(9, 7), layout="constrained")
    mid = np.median(curves, axis=0)
    lo, hi = np.quantile(replicates, [0.025, 0.975], axis=0)
    ax[0].plot(time, observed, ".", color=".25", label="98 short-cadence events")
    ax[0].plot(time, mid, label="Profiled eccentric + free quadratic model")
    ax[0].set_ylabel("Normalized flux")
    ax[0].legend()
    ax[1].fill_between(
        time,
        (lo - mid) * 1e6,
        (hi - mid) * 1e6,
        color="C0",
        alpha=0.23,
        label="95% replicated residual band",
    )
    ax[1].plot(time, (observed - mid) * 1e6, "k.", label="Observed")
    ax[1].plot(
        time,
        np.array(json.loads((DEST / "A0.json").read_text())["phase_res_ppm"]),
        lw=1,
        label="Restricted fit",
    )
    ax[1].set(xlabel="Hours from predicted midpoint", ylabel="Residual (ppm)")
    ax[1].legend()
    f.savefig(DEST / "predictive.png", dpi=160)
    plt.close(f)
    f, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
    p = chain.reshape(-1, chain.shape[-1])[::3]
    hk = np.array([physical(obs.row, m.names, v[:-1])[1:3] for v in p])
    for a, (x, y, xlabel, ylabel) in zip(
        axes.flat,
        [
            (hk[:, 1], p[:, -1], "e sin ω", "Density (kg/m³)"),
            (p[:, 1], p[:, -1], "Impact parameter", "Density (kg/m³)"),
            (p[:, 3], p[:, 1], "q₁", "Impact parameter"),
            (p[:, 4], p[:, 1], "q₂", "Impact parameter"),
            (p[:, 2], p[:, -1], "Radius ratio", "Density (kg/m³)"),
            (hk[:, 0], hk[:, 1], "e cos ω", "e sin ω"),
        ],
    ):
        a.hexbin(x, y, gridsize=30, mincnt=1, cmap="Blues")
        a.set(xlabel=xlabel, ylabel=ylabel)
    f.savefig(DEST / "reference_joint.png", dpi=160)
    plt.close(f)


if __name__ == "__main__":
    main()
