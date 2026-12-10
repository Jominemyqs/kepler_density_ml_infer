"""Summarize ablations and replicate the final event-noise reference on the SC design."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from koi97_ablate import MODELS
from koi97_event_noise import EventNoise
from koi97_events import DEST, Events, binned, write_json


def read(name):
    return json.loads((DEST / (name + ".json")).read_text())


def main():
    obs = Events()
    m = EventNoise(obs)
    noise = read("event_noise")
    chain = np.load(DEST / "event_noise_chain.npz")["chain"]
    flat = chain.reshape(-1, chain.shape[-1])
    rng = np.random.default_rng(9740)
    trend = obs.data["TREND"][obs.data["FLAG"] == 0]
    err = m.s / trend
    observed, formal, _ = binned(m.t, m.y / trend, err, obs.edges)
    oot = abs(m.t) > obs.row["T_HALF"]
    adj = (
        (m.epoch[1:] == m.epoch[:-1])
        & oot[1:]
        & oot[:-1]
        & (np.diff(m.t) < 1.5 * 58.8488 / 86400)
    )
    rep = []
    mean = []
    metrics = []
    for shape in [np.array(noise["best"]), *flat[rng.choice(len(flat), 250), :-1]]:
        transit = m.predict(shape)
        mu = np.zeros_like(transit)
        replicate = np.empty_like(mu)
        sd = np.exp(shape[-1])
        chi = 0.0
        for i, basis in zip(m.blocks, m.bases):
            model = transit[i]
            z = (m.y[i] - model) / m.s[i]
            design = np.column_stack([basis * model[:, None], (model - 1) / m.s[i]])
            prec = np.r_[np.full(design.shape[1] - 1, 0.05**-2), sd**-2]
            precision = design.T @ design + np.diag(prec)
            coeff = np.linalg.solve(precision, design.T @ z)
            cond = z - design @ coeff
            chi += cond @ cond + (coeff * prec) @ coeff
            # Population mean conditional on event baseline; independent replicated depth.
            mu[i] = model + (design[:, :-1] @ coeff[:-1]) * m.s[i]
            nuisance = coeff + np.linalg.solve(
                np.linalg.cholesky(precision).T, rng.normal(size=len(coeff))
            )
            nuisance[-1] = rng.normal(scale=sd)
            replicate[i] = (
                model + (design @ nuisance + rng.normal(size=len(i))) * m.s[i]
            )
        pred = binned(m.t, mu / trend, err, obs.edges)[0]
        pred_rep = binned(m.t, replicate / trend, err, obs.edges)[0]
        if not mean:
            best = {
                "marginal_mahalanobis": chi,
                "raw_population_rms_ppm": 1e6 * np.sqrt(np.mean((m.y - mu) ** 2)),
                "max_phase_res_ppm": max(abs(observed - pred)) * 1e6,
                "feature_ppm": (observed - pred)[47] * 1e6,
            }
        mean.append(pred)
        rep.append(pred_rep)

        def statistics(y, fold, mu=mu, pred=pred):
            z = (y - mu) / m.s
            return [
                np.sum(((fold - pred) / formal) ** 2),
                np.max(abs((fold - pred) / formal)),
                np.corrcoef(z[:-1][adj], z[1:][adj])[0, 1],
                np.std(z[oot]),
            ]

        metrics.append([statistics(m.y, observed), statistics(replicate, pred_rep)])
    mean, rep = np.array(mean[1:]), np.array(rep[1:])
    metrics = np.array(metrics[1:])
    write_json(
        "event_noise_predictive.json",
        dict(
            **best,
            statistics=["fold_ss", "fold_max_abs_z", "oot_lag1", "oot_z_sd"],
            observed_medians=np.median(metrics[:, 0], axis=0),
            replicate_q025_median_q975=np.quantile(
                metrics[:, 1], [0.025, 0.5, 0.975], axis=0
            ),
            upper_fractions=np.mean(metrics[:, 1] >= metrics[:, 0], axis=0),
        ),
    )
    np.savez_compressed(
        DEST / "event_noise_predictive.npz",
        phase_day=obs.phase,
        observed=observed,
        model=mean,
        replicate=rep,
        metrics=metrics,
    )
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    phase = obs.phase * 24
    mid = np.median(mean, axis=0)
    axes[0, 0].plot(phase, observed, "k.", ms=3)
    axes[0, 0].plot(phase, mid, lw=1)
    axes[0, 0].set(xlabel="Hours from midpoint", ylabel="Normalized flux")
    lo, hi = np.quantile(rep, [0.025, 0.975], axis=0)
    axes[1, 0].fill_between(
        phase, (lo - mid) * 1e6, (hi - mid) * 1e6, alpha=0.25, label="95% replicate"
    )
    axes[1, 0].plot(phase, (observed - mid) * 1e6, "k.", label="Observation")
    axes[1, 0].set(xlabel="Hours from midpoint", ylabel="Residual (ppm)")
    axes[1, 0].legend()
    k = obs.row["ESINW"] + flat[:, 6] * np.where(
        flat[:, 6] >= 0, obs.row["ESINW_EUP"], abs(obs.row["ESINW_ELO"])
    )
    axes[0, 1].hexbin(k, flat[:, -1], gridsize=30, mincnt=1, cmap="Blues")
    axes[0, 1].set(xlabel="e sin ω", ylabel="Physical density (kg/m³)")
    for j, c in enumerate(chain):
        axes[1, 1].plot(
            np.arange(0, len(c), 10), c[::10, -1], alpha=0.55, lw=0.7, label=str(j + 1)
        )
    axes[1, 1].set(xlabel="Retained iteration", ylabel="Density (kg/m³)")
    axes[1, 1].legend(ncol=4, title="Independent chain")
    fig.savefig(DEST / "event_noise_reference.png", dpi=165)
    plt.close(fig)

    rows = []
    for label in [*MODELS, "event_noise"]:
        d = read(label)
        q = d["quantiles"][-1]
        if label == "event_noise":
            names = d["columns"][:-1]
            rho = d["best_rho"]
            data = {
                "representation": "unbinned, polynomial and random depth marginalized",
                "n": len(m.t),
                "chi2": None,
                "marginal_mahalanobis": best["marginal_mahalanobis"],
                "rms_ppm": best["raw_population_rms_ppm"],
                "max_phase_ppm": best["max_phase_res_ppm"],
                "feature_ppm": best["feature_ppm"],
                "sample_seconds": d["sample_and_check_seconds"],
            }
        else:
            names = d["names"]
            rho = d["best_rho"]
            data = {
                "representation": d["representation"],
                "n": d["n"],
                "chi2": d["data_chi2"],
                "marginal_mahalanobis": None,
                "rms_ppm": d["rms_ppm"],
                "max_phase_ppm": d["peak_phase_ppm"],
                "feature_ppm": d["feature_ppm"],
                "sample_seconds": d["sample_seconds"],
            }
        rows.append(
            dict(
                model=label,
                free_coordinates=" ".join(names),
                best_rho=rho,
                best_b=d["best"][1],
                best_radius_ratio=d["best"][2],
                best_parameters=json.dumps(dict(zip(names, d["best"]))),
                rho_p025=q[0],
                rho_p16=q[1],
                rho_median=q[2],
                rho_p84=q[3],
                rho_p975=q[4],
                fractional_half_width=(q[3] - q[1]) / (2 * q[2]),
                max_rhat=max(d["rhat"]),
                min_ess=min(d["ess"]),
                density_ess=d["ess"][-1],
                fit_seconds=d["fit_seconds"],
                **data,
            )
        )
    pd.DataFrame(rows).to_csv(DEST / "ablations.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    for i, row in enumerate(rows):
        q = [
            row[k] for k in ("rho_p025", "rho_p16", "rho_median", "rho_p84", "rho_p975")
        ]
        ax.plot([q[0], q[-1]], [i, i], color="C0", lw=1)
        ax.plot([q[1], q[3]], [i, i], color="C0", lw=3)
        ax.plot(q[2], i, "o", color="C0", ms=4)
    ax.set(
        yticks=np.arange(len(rows)),
        yticklabels=[r["model"] for r in rows],
        xlabel="Stellar density (kg/m³), central 68% and 95%",
    )
    ax.invert_yaxis()
    ax.axvspan(230, 260, alpha=0.12, color="green", label="Seismic 245 ± 15")
    ax.legend()
    fig.savefig(DEST / "density_intervals.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    main()
