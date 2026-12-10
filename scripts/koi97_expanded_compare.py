"""Compare released neural draws, matched summary MCMC and full-data references."""

import json
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from koi97_events import DEST
from koi97_expanded import FIXED_SD, OUT, Experiment, save_json
from koi97_expanded_evaluate import COLS, diagnostic_coords
from koi97_expanded_flow import Posterior
from scipy.stats import ks_2samp

CHAINS = {
    "real": {"Afold": "ref", "Bfold": "refined", "Bevent": "ref"},
    "0": {"Afold": "mh", "Bfold": "refined", "Bevent": "refined"},
    "1": {"Afold": "mh", "Bfold": "mh", "Bevent": "mh"},
    "2": {"Bevent": "refined"},
}


def convert(chain):
    x = chain[:, :, :-1].reshape(-1, chain.shape[-1] - 1)
    return np.c_[x, np.full(len(x), np.log(FIXED_SD))] if x.shape[1] == 8 else x


def compare():
    s = Experiment()
    test = np.load(OUT / "test.npz")
    rng = np.random.default_rng(6761)
    intervals = []
    comparisons = []
    bench = {}
    predict = []
    saved = {}
    predicted = {}
    for which, labels in CHAINS.items():
        for key, method in labels.items():
            stage = int(key[0] == "B")
            y = s.real if which == "real" else test["y"][int(which), stage]
            post = Posterior(s, key, "calibrated")
            begin = perf_counter()
            embed = s.embed(y)
            embed_s = perf_counter() - begin
            begin = perf_counter()
            npe, accept = post.sample(embed, 4096, 6740, y)
            sample_s = perf_counter() - begin
            ref = method + "_" + which + "_" + key
            mc = convert(np.load(OUT / (ref + "_chain.npz"))["chain"])
            diag = json.loads((OUT / (ref + ".json")).read_text())
            A = diagnostic_coords(s, npe)
            B = diagnostic_coords(s, mc)
            saved[which + "_" + key] = npe
            each = {"NPE": (A, npe), "MCMC": (B, mc)}
            if which == "real":
                base = (
                    OUT / "ref_real_Afull_chain.npz"
                    if stage == 0
                    else DEST / "event_noise_chain.npz"
                )
                raw = convert(np.load(base)["chain"])
                each["full MCMC"] = (diagnostic_coords(s, raw), raw)
            for typ, (vals, params) in each.items():
                q = np.quantile(vals, [0.025, 0.16, 0.5, 0.84, 0.975], axis=0)
                for j, name in enumerate(COLS):
                    if stage == 0 and j == 8:
                        continue
                    intervals.append(
                        {
                            "case": which,
                            "model": key,
                            "estimator": typ,
                            "parameter": name,
                            "p025": q[0, j],
                            "p16": q[1, j],
                            "median": q[2, j],
                            "p84": q[3, j],
                            "p975": q[4, j],
                        }
                    )
                if typ == "full MCMC":
                    continue
                curves = []
                mus = []
                tobs = []
                trep = []
                for i in rng.integers(len(params), size=140):
                    v = params[i]
                    rep = s.simulate_pair(v, rng)[stage]
                    mu = s.compress(s.mean_curve(v))
                    curves.append(rep[: s.nb])
                    mus.append(mu[: s.nb])

                    def stats(x, mu=mu):
                        return [
                            np.max(np.abs((x[: s.nb] - mu[: s.nb]) / s.err)),
                            np.std((x[s.nb :] - x[s.central]) / s.cs, ddof=1),
                        ]

                    tobs.append(stats(y))
                    trep.append(stats(rep))
                tobs, trep = np.array(tobs), np.array(trep)
                predict.append(
                    {
                        "case": which,
                        "model": key,
                        "estimator": typ,
                        "fold_max_obs": np.median(tobs[:, 0]),
                        "fold_max_p": np.mean(trep[:, 0] >= tobs[:, 0]),
                        "center_spread_obs": np.median(tobs[:, 1]),
                        "center_spread_p": np.mean(trep[:, 1] >= tobs[:, 1]),
                    }
                )
                predicted[which + "_" + key + "_" + typ] = np.array(curves)
                predicted[which + "_" + key + "_" + typ + "_mean"] = np.array(mus)
            qa, qb = [np.quantile(a, [0.16, 0.5, 0.84], axis=0) for a in [A, B]]
            ix = [j for j in range(A.shape[1]) if stage or j != 8]
            delta = (qa[1, ix] - qb[1, ix]) / ((qb[2, ix] - qb[0, ix]) / 2)
            ratio = (qa[2, ix] - qa[0, ix]) / (qb[2, ix] - qb[0, ix])
            # Joint discrepancies after whitening by the matched chain in sampling coordinates.
            va = npe[:, : 8 + stage]
            vb = mc[:, : 8 + stage]
            L = np.linalg.cholesky(np.cov(vb.T))
            w1 = np.linalg.solve(L, (va - vb.mean(0)).T).T
            w2 = np.linalg.solve(L, (vb - vb.mean(0)).T).T
            directions = rng.normal(size=(48, L.shape[0]))
            joint = [ks_2samp(w1 @ u, w2 @ u).statistic for u in directions]
            ca, cb = np.corrcoef(A[:, ix].T), np.corrcoef(B[:, ix].T)
            comparisons.append(
                {
                    "case": which,
                    "model": key,
                    "reference": ref,
                    "ess_min": min(diag["ess"]),
                    "rhat_max": max(diag["rhat"]),
                    "rho_k_npe": ca[0, 6],
                    "rho_k_mcmc": cb[0, 6],
                    "epoch_h_npe": ca[7, 5],
                    "epoch_h_mcmc": cb[7, 5],
                    "max_median_shift_halfwidth": max(abs(delta)),
                    "worst_median": COLS[ix[np.argmax(abs(delta))]],
                    "density_width_ratio": ratio[0],
                    "min_width_ratio": min(ratio),
                    "max_width_ratio": max(ratio),
                    "max_corr_error": np.max(abs(ca - cb)),
                    "max_marginal_KS": max(
                        ks_2samp(A[:, i], B[:, i]).statistic for i in ix
                    ),
                    "median_projected_KS": np.median(joint),
                    "max_projected_KS": max(joint),
                    "support_acceptance": accept,
                    "embedding_seconds": embed_s,
                    "draw4096_seconds": sample_s,
                    "mcmc_seconds": diag["seconds"],
                }
            )
            if which == "real":
                times = []
                for j in range(12):
                    start = perf_counter()
                    post.sample(s.embed(y), 1024, 9830 + j, y)
                    times.append(perf_counter() - start)
                bench[key] = np.median(times)
    pd.DataFrame(intervals).to_csv(OUT / "posterior_intervals.csv", index=False)
    pd.DataFrame(comparisons).to_csv(OUT / "matched_comparisons.csv", index=False)
    pd.DataFrame(predict).to_csv(OUT / "predictive_checks.csv", index=False)
    np.savez_compressed(OUT / "comparison_draws.npz", **saved)
    np.savez_compressed(
        OUT / "predictive_draws.npz",
        phase_day=(s.edges[1:] + s.edges[:-1]) / 2,
        observed=s.real[: s.nb],
        **predicted,
    )
    np.savez_compressed(
        OUT / "observing_design.npz",
        edges=s.edges,
        epoch=s.raw.obs.epochs,
        clean_points_per_event_bin=s.count,
        formal_fold_sigma=s.err,
        formal_center_sigma=s.cs,
        center_epochs=s.raw.obs.epochs[s.good],
        weights=s.frac,
        real_summary=s.real,
    )
    save_json(OUT / "inference_timing.json", bench)


def figures():
    from koi97_expanded_evaluate import COLS

    figdir = OUT / "figures"
    figdir.mkdir(exist_ok=True)
    ranks = pd.read_csv(OUT / "calibrated_test_ranks.csv")
    coverage = pd.read_csv(OUT / "calibrated_test_coverage.csv")
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
    for key, color in zip(("Afold", "Bfold", "Bevent"), ("C0", "C1", "C2")):
        loss = np.array(
            json.loads((OUT / ("matched_" + key + ".json")).read_text())["history"]
        )
        axes[0, 0].plot(loss[:, 0], ls="--", c=color)
        axes[0, 0].plot(loss[:, 1], c=color, label=key)
        row = (
            coverage[(coverage.method == key) & (coverage.group == "all")]
            .set_index("parameter")
            .reindex(COLS)
        )
        axes[0, 1].plot(
            np.arange(len(COLS)), row.cover68, "o-", color=color, label=key, ms=3
        )
        for a, param in zip(
            axes.flat[2:], ["rho_kg_m3", "epoch_seconds", "depth_sd", "logrho_apparent"]
        ):
            v = ranks[(ranks.method == key) & (ranks.parameter == param)][
                "rank"
            ].to_numpy()
            if len(v):
                z = np.sort(v)
                a.plot(z, np.arange(1, len(z) + 1) / len(z) - z, color=color, lw=1)
            a.set(
                xlabel="Posterior rank fraction",
                ylabel="Empirical CDF − uniform",
                title=param,
            )
            a.axhline(0, color=".6", lw=0.6)
    axes[0, 0].set(
        xlabel="Epoch",
        ylabel="Transformed NLL",
        title="Training (dashed) and validation",
    )
    axes[0, 0].legend()
    axes[0, 1].axhspan(0.68 - 2 * 0.029, 0.68 + 2 * 0.029, color=".9")
    axes[0, 1].axhline(0.68, color="k", lw=0.8)
    axes[0, 1].set(
        xticks=np.arange(len(COLS)),
        xticklabels=["ρ", "b", "r", "q1", "q2", "h", "k", "Δt", "sd", "app", "time"],
        ylabel="68% test coverage",
        title="256 prior-predictive tests",
    )
    fig.savefig(figdir / "calibration.png", dpi=160)
    plt.close(fig)
    s = Experiment()
    data = np.load(OUT / "comparison_draws.npz")
    fig, ax = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    for i, which in enumerate(["real", "0", "1"]):
        key = "Bevent"
        mc = convert(
            np.load(
                OUT / (CHAINS[which][key] + "_" + which + "_" + key + "_chain.npz")
            )["chain"]
        )
        for name, v, c in [("MCMC", mc, "C1"), ("NPE", data[which + "_" + key], "C0")]:
            x = diagnostic_coords(s, v)
            ix = np.random.default_rng(10).choice(len(x), 420)
            ax[0, i].scatter(x[ix, 6], x[ix, 0], s=3, alpha=0.25, color=c, label=name)
            ax[1, i].scatter(x[ix, 5], x[ix, 7], s=3, alpha=0.25, color=c)
        ax[0, i].set(
            xlabel="e sin ω",
            ylabel="Density (kg/m³)",
            title="KOI-97.01" if which == "real" else "Synthetic " + which,
        )
        ax[1, i].set(xlabel="e cos ω", ylabel="Epoch offset (s)")
    ax[0, 0].legend()
    fig.savefig(figdir / "joint.png", dpi=160)
    plt.close(fig)
    p = np.load(OUT / "predictive_draws.npz")
    hours = p["phase_day"] * 24
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), layout="constrained")
    base = p["real_Bevent_MCMC_mean"].mean(0)
    for method, color in [("NPE", "C0"), ("MCMC", "C1")]:
        lo, mid, hi = np.quantile(
            p["real_Bevent_" + method], [0.025, 0.5, 0.975], axis=0
        )
        axes[0].plot(hours, mid, c=color, label=method)
        axes[1].fill_between(
            hours,
            (lo - base) * 1e6,
            (hi - base) * 1e6,
            color=color,
            alpha=0.22,
            label=method + " 95%",
        )
    axes[0].plot(hours, p["observed"], "k.", ms=3)
    axes[0].legend()
    axes[0].set_ylabel("Normalized flux")
    axes[1].plot(hours, (p["observed"] - base) * 1e6, "k.", label="Observation")
    axes[1].legend()
    axes[1].set(xlabel="Hours from catalog epoch", ylabel="Residual (ppm)")
    fig.savefig(figdir / "real_predictive.png", dpi=160)
    plt.close(fig)

    table = pd.read_csv(OUT / "posterior_intervals.csv")
    real = table[table.case == "real"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
    selections = [
        ("Bfold", "NPE", "Folded NPE"),
        ("Bfold", "MCMC", "Folded MCMC"),
        ("Bevent", "NPE", "Event-aware NPE"),
        ("Bevent", "MCMC", "Event-aware MCMC"),
        ("Bevent", "full MCMC", "Full-window MCMC"),
    ]
    for ax, par, unit in zip(
        axes,
        ["rho_kg_m3", "depth_sd"],
        ["Stellar density (kg/m³)", "Scatter (% of transit depth)"],
    ):
        for j, (model, method, title) in enumerate(selections):
            row = real[
                (real.model == model)
                & (real.estimator == method)
                & (real.parameter == par)
            ].iloc[0]
            scale = 100 if par == "depth_sd" else 1
            color = "C0" if method == "NPE" else "C1"
            ax.plot([row.p025 * scale, row.p975 * scale], [j, j], lw=1, color=color)
            ax.plot([row.p16 * scale, row.p84 * scale], [j, j], lw=4, color=color)
            ax.plot(row["median"] * scale, j, "o", color=color, ms=4)
        ax.set(
            yticks=range(5), yticklabels=[item[2] for item in selections], xlabel=unit
        )
        ax.invert_yaxis()
        if par == "depth_sd":
            ax.set_xscale("log")
    fig.savefig(figdir / "event_information.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 1 or "compare" in sys.argv:
        compare()
    if len(sys.argv) == 1 or "figures" in sys.argv:
        figures()
