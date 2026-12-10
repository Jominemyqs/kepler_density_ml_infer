"""Aggregate paired metrics and render the paper-scale benchmark figures."""

import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from koi97_bench_compare import reference
from koi97_expanded import physical_samples, save_json
from koi97_projection import OUT, Projection

KEYS = [(r, m) for r in ("R0", "R1") for m in ("MDN", "NSF")]
COLORS = ["#117768", "#ae6614", "#2556a2", "#b3426b"]
FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)


def data(rep, method, file):
    return pd.read_csv(OUT / f"{rep}_{method}_{file}_metrics.csv.gz")


def main():
    allrows = []
    budgets = []
    noise = []
    distance = pd.read_csv(OUT / "joint_distances.csv")
    intervals = pd.read_csv(OUT / "posterior_intervals.csv")
    lat = json.loads((OUT / "latency.json").read_text())
    plt.rcParams.update(
        {"font.size": 9, "axes.spines.top": False, "axes.spines.right": False}
    )
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    scores = {}
    for index, (rep, arch) in enumerate(KEYS):
        tag = f"{rep}_{arch}"
        clr = COLORS[index]
        cfg = json.loads((OUT / (tag + ".json")).read_text())
        p = data(rep, arch, "independent")
        rho = p[p.param == "rho_kg_m3"]
        sd = p[p.param == "depth_sd"]
        scores[tag] = rho.nll.to_numpy()
        rec = intervals.query('case=="real" and rep==@rep and method==@arch').set_index(
            "param"
        )
        rr = rec.loc["rho_kg_m3"]
        ds = rec.loc["depth_sd"]
        j = distance.query(
            'case!="real" and rep==@rep and comparison==@arch and qualified'
        )
        row = dict(
            rep=rep,
            method=arch,
            n_train=cfg["n"],
            physical_nll=rho.nll.mean(),
            physical_nll_se=rho.nll.sem(),
            density=rr["median"],
            rho16=rr.p16,
            rho84=rr.p84,
            rho_frac=(rr.p84 - rr.p16) / (2 * rr["median"]),
            sd_percent=ds["median"] * 100,
            sd16_percent=ds.p16 * 100,
            sd84_percent=ds.p84 * 100,
            coverage68=rho.cover68.mean(),
            coverage_sd68=sd.cover68.mean(),
            n_matched_synthetic=len(j),
            sw_median=j.sw.median(),
            sw_max=j.sw.max(),
            max_marginal_shift=j.max_abs_shift.max(),
            calibration_seconds=json.loads(
                (OUT / (tag + "_independent_timing.json")).read_text()
            )["seconds"],
            train_seconds=cfg["seconds"],
            search_seconds=cfg["tuning_seconds"],
            feature_seconds=cfg["prep_seconds"],
            infer1024_seconds=lat[tag]["latency1024"],
        )
        allrows.append(row)
        for n in (1504, 3552, 8160):
            path = (
                OUT / (tag + ".json")
                if n == 8160
                else OUT / f"{tag}_{cfg['variant']}_n{n}.json"
            )
            c = json.loads(path.read_text())
            budgets.append(
                dict(
                    rep=rep,
                    arch=arch,
                    n=n,
                    val_nll=c["best"],
                    seconds=c["seconds"],
                    epoch=c["epoch"],
                )
            )
        x = np.array([0.50, 0.68, 0.90, 0.95])
        y = [rho["cover" + str(round(i * 100))].mean() for i in x]
        axes[0, 0].plot(x, y, marker=".", label=tag.replace("_", " "), color=clr)
        axes[0, 1].hist(
            (rho["rank"] + 0.5) / 513,
            bins=np.linspace(0, 1, 11),
            histtype="step",
            color=clr,
        )
        ax = axes[1, 0]
        ax.plot(
            range(1, 5),
            rho.groupby(pd.qcut(rho.ecc, 4, labels=False)).cover68.mean(),
            color=clr,
            marker="o",
            ms=3,
        )
        for donor, file in [
            ("Gaussian", "independent"),
            ("Q6", "empirical_q6"),
            ("Q7", "empirical"),
        ]:
            d = data(rep, arch, file)
            for param, sub in d[d.i < 96].groupby("param"):
                paired = p[(p.param == param) & (p.i < 96)].sort_values("i")
                delta = (
                    sub.sort_values("i").cover68.to_numpy() - paired.cover68.to_numpy()
                )
                noise.append(
                    dict(
                        rep=rep,
                        arch=arch,
                        donor=donor,
                        param=param,
                        n=len(sub),
                        coverage68=sub.cover68.mean(),
                        delta=delta.mean(),
                        paired_se=delta.std(ddof=1) / np.sqrt(len(sub)),
                    )
                )
        coverage = [
            r["coverage68"]
            for r in noise
            if r["param"] == "rho_kg_m3" and r["rep"] == rep and r["arch"] == arch
        ]
        axes[1, 1].plot([0, 1, 2], coverage, color=clr, marker="o", ms=3)
    pd.DataFrame(allrows).to_csv(OUT / "benchmark.csv", index=False)
    pd.DataFrame(budgets).to_csv(OUT / "learning_curves.csv", index=False)
    pd.DataFrame(noise).to_csv(OUT / "paired_transfer.csv", index=False)
    delta = {}
    for rep in ("R0", "R1"):
        d = scores[rep + "_MDN"] - scores[rep + "_NSF"]
        delta[rep] = dict(mean=d.mean(), paired_se=d.std(ddof=1) / np.sqrt(len(d)))
    save_json(OUT / "paired_scores.json", delta)
    ax = axes[0, 0]
    xx = np.linspace(0.45, 0.98, 90)
    ax.plot(xx, xx, color=".55", ls="--", lw=1)
    ax.fill_between(
        xx,
        xx - 1.96 * np.sqrt(xx * (1 - xx) / 512),
        xx + 1.96 * np.sqrt(xx * (1 - xx) / 512),
        color=".85",
        zorder=-2,
    )
    ax.set(
        xlabel="Nominal credible mass",
        ylabel="Density coverage",
        title="512 independent prior draws",
    )
    ax.legend(frameon=False, fontsize=8)
    axes[0, 1].axhline(51.2, ls="--", lw=1, color=".5")
    axes[0, 1].set(
        xlabel="Fraction of posterior draws below true density",
        ylabel="Test cases",
        title="Density SBC ranks",
    )
    axes[1, 0].axhline(0.68, ls="--", lw=1, color=".5")
    axes[1, 0].set(
        xticks=range(1, 5),
        xlabel="True eccentricity quartile",
        ylabel="Density coverage at 68%",
        title="Selection on simulation truth",
    )
    axes[1, 1].set(
        xticks=[0, 1, 2],
        xticklabels=["Gaussian", "Q6 blocks", "Q7 blocks"],
        ylabel="Density coverage at 68%",
        title="96 paired noise-transfer cases",
    )
    fig.savefig(FIG / "calibration.png", dpi=175)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    selected = intervals.query('case=="real" and method=="MCMC"').set_index(
        ["rep", "param"]
    )
    for ix, (name, unit) in enumerate(
        [("rho_kg_m3", "Density (kg m⁻³)"), ("depth_sd", "Event-depth dispersion (%)")]
    ):
        ax = axes[ix]
        for i, rep in enumerate(("R0", "R1", "full")):
            d = selected.loc[(rep, name)]
            f = 100 if ix else 1
            ax.plot([f * d.p025, f * d.p975], [i, i], color=".5", lw=1)
            ax.plot([f * d.p16, f * d.p84], [i, i], lw=4, color="#2556a2")
            ax.plot(f * d["median"], i, "o", color="#102b4c")
        ax.set(
            yticks=range(3),
            yticklabels=["Central", "Full transit", "Full window"],
            xlabel=unit,
            title="KOI-97.01",
        )
    fig.savefig(FIG / "representation.png", dpi=175)
    plt.close(fig)
    s = Projection("R1")
    cases = json.loads((OUT / "cases.json").read_text())
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.3), layout="constrained")
    rng = np.random.default_rng(7202)
    for col, label in enumerate(("real", "high_e1", "density_edge")):
        case = cases[label]
        v, _, _ = reference("R1", case)
        for method, src, clr in [("MCMC", v.reshape(-1, 9), "#222222")] + [
            (m, np.load(OUT / f"R1_{m}_{case}.npz")["v"], c)
            for m, c in zip(("MDN", "NSF"), COLORS[2:])
        ]:
            pp = physical_samples(s.row, src[rng.integers(len(src), size=480)])
            for ax, i, j in [(axes[0, col], 6, 0), (axes[1, col], 5, 7)]:
                ax.scatter(
                    pp[:, i],
                    pp[:, j],
                    s=3,
                    alpha=0.2,
                    color=clr,
                    rasterized=True,
                    label=method,
                )
        axes[0, col].set_title(label.replace("_", " "))
        axes[0, col].set_xlabel("e sin ω")
        axes[1, col].set_xlabel("e cos ω")
    axes[0, 0].set_ylabel("Density (kg m⁻³)")
    axes[1, 0].set_ylabel("Epoch offset (s)")
    axes[0, 0].legend(frameon=False, markerscale=2)
    fig.savefig(FIG / "joint_ridges.png", dpi=175)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4.3), layout="constrained")
    for k, (rep, arch) in enumerate(KEYS):
        tab = (
            distance.query("rep==@rep and comparison==@arch")
            .set_index("case")
            .loc[list(cases)]
        )
        xx = np.arange(len(cases)) + (k - 1.5) * 0.12
        ax.errorbar(
            xx,
            tab.sw,
            yerr=tab.sw_mc_sd,
            fmt="o",
            ms=4,
            color=COLORS[k],
            label=rep + " " + arch,
        )
    ax.set(
        xticks=np.arange(len(cases)),
        xticklabels=list(cases),
        ylabel="Whitened sliced Wasserstein distance",
        xlabel="Matched reference case",
    )
    ax.tick_params(axis="x", labelrotation=20)
    ax.legend(ncol=4, frameon=False)
    fig.savefig(FIG / "matched_distances.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main()
