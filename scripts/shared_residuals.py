"""Sensitivity to the delivered upward-outlier mask with identical phase bins."""

import json
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from shared_segments import OUT, load, Simulator, LOW, HIGH


def run():
    s = Simulator(OUT / "folded.npz")
    r, d = load("KOI-97.01")
    edges = np.linspace(-r["T_HALF"], r["T_HALF"], 61)
    summary = {}
    fig, ax = plt.subplots(2, 1, figsize=(8, 5), sharex=True, layout="constrained")
    for label, mask in [
        ("delivered", d["FLAG"] == 0),
        ("include_upward", (d["FLAG"] & 5) == 0),
    ]:
        counts = []
        nodes = []
        weights = []
        flux = []
        err = []
        for l, u in zip(edges[:-1], edges[1:]):
            i = np.flatnonzero(mask & (d["DT"] >= l) & (d["DT"] < u))
            i = i[np.argsort(d["DT"][i])]
            w = d["FLUX_DET_ERR"][i].astype(float) ** -2
            k = np.array_split(np.arange(len(i)), 8)
            nodes.append([np.average(d["DT"][i[v]], weights=w[v]) for v in k])
            weights.append([w[v].sum() / w.sum() for v in k])
            flux.append(np.average(d["FLUX_DET"][i], weights=w))
            err.append(w.sum() ** -0.5)
            counts.append(len(i))
        np.savez(
            OUT / (label + "_grid.npz"),
            phase=s.phase,
            grid=nodes,
            weights=weights,
            flux=flux,
            error=err,
            ld=s.p.u,
            cadence=58.8488 / 86400,
            subsamples=5,
            period=r["NEA_PERIOD"],
        )
        model = Simulator(OUT / (label + "_grid.npz"))
        f = least_squares(
            lambda t: (model.flux - model.curve(t)) / model.error,
            (LOW + HIGH) / 2,
            bounds=(LOW, HIGH),
        )
        summary[label] = dict(
            chi2=sum(f.fun**2),
            rho=10 ** f.x[0],
            n=sum(counts),
            max_sigma=max(abs(f.fun)),
        )
        ax[0].plot(s.phase * 24, flux, ".", label=label)
        ax[1].plot(s.phase * 24, f.fun, ".-", label=label)
        if label == "delivered":
            ax[0].plot(s.phase * 24, model.curve(f.x), "k-", lw=1, label="C1 fit")
    ax[0].set_ylabel("Normalized flux")
    ax[0].legend()
    ax[1].axhline(0, color=".5")
    ax[1].set(xlabel="Hours from predicted center", ylabel="Residual / formal error")
    fig.savefig(OUT / "observed_residuals.png", dpi=160)
    plt.close(fig)
    (OUT / "observed_residuals.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run()
