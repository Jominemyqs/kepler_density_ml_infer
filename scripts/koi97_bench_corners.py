"""Pairwise posterior validation using the saved, matched R1 posterior samples."""

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from scipy.ndimage import gaussian_filter

from koi97_bench_compare import reference
from koi97_expanded import physical_samples
from koi97_projection import OUT, Projection

LABELS = [
    r"$\rho_\star$ (kg m$^{-3}$)",
    r"$b$",
    r"$R_p/R_\star$",
    r"$q_1$",
    r"$q_2$",
    r"$e\cos\omega$",
    r"$e\sin\omega$",
    r"$\Delta t_0$ (s)",
    r"$s_d$ (% of depth)",
]
COLORS = {"MCMC": "#242424", "MDN": "#1874a2", "NSF": "#bc476c"}
MASSES = (0.95, 0.68)


def contour(ax, x, y, bx, by, color):
    grid = np.histogram2d(x, y, bins=(bx, by))[0].T
    smoothed = gaussian_filter(grid, 0.75, mode="reflect")
    heights = np.sort(smoothed.ravel())[::-1]
    # Include all posterior draws in the mass denominator, even beyond the plot.
    cum = np.cumsum(heights) / len(x)
    thresholds = heights[np.searchsorted(cum, MASSES)]
    cx, cy = [(b[:-1] + b[1:]) / 2 for b in (bx, by)]
    for level, style in zip(thresholds, (":", "-")):
        ax.contour(
            cx,
            cy,
            smoothed,
            levels=[level],
            colors=[color],
            linewidths=1.25,
            linestyles=style,
        )


def corner(samples, truth, indices, title, colors=None, density_log_bounds=(2.1, 3.4)):
    colors = COLORS if colors is None else colors
    n = len(indices)
    fig, axes = plt.subplots(n, n, figsize=(2.0 * n + 1, 1.85 * n + 1))
    fig.subplots_adjust(
        left=0.09, bottom=0.09, right=0.98, top=0.91, wspace=0.10, hspace=0.11
    )
    fig.suptitle(title, x=0.09, y=0.975, ha="left", fontsize=16)
    bins = {}
    for j in indices:
        limits = np.array(
            [np.quantile(v[:, j], [0.001, 0.999]) for v in samples.values()]
        )
        low, high = limits[:, 0].min(), limits[:, 1].max()
        if truth is not None:
            low, high = min(low, truth[j]), max(high, truth[j])
        pad = 0.04 * (high - low)
        low, high = low - pad, high + pad
        if j in (3, 4):
            low, high = max(0.0, low), min(1.0, high)
        if j == 0:
            low, high = (
                max(10 ** density_log_bounds[0], low),
                min(10 ** density_log_bounds[1], high),
            )
        bins[j] = np.linspace(low, high, 61)
    for row, i in enumerate(indices):
        for col, j in enumerate(indices):
            ax = axes[row, col]
            if col > row:
                ax.set_axis_off()
                continue
            for name, v in samples.items():
                if row == col:
                    heights = np.histogram(v[:, j], bins=bins[j])[0] / (
                        len(v) * np.diff(bins[j])
                    )
                    ax.stairs(heights, bins[j], color=colors[name], lw=1.25)
                else:
                    contour(ax, v[:, j], v[:, i], bins[j], bins[i], colors[name])
            if truth is not None:
                if i == j:
                    ax.axvline(truth[j], color="#84661c", lw=1, ls="--")
                else:
                    ax.plot(
                        truth[j], truth[i], "+", color="#84661c", markersize=7, mew=1.3
                    )
            ax.set_xlim(bins[j][[0, -1]])
            if i != j:
                ax.set_ylim(bins[i][[0, -1]])
            ax.xaxis.set_major_locator(MaxNLocator(3, prune="both"))
            ax.yaxis.set_major_locator(MaxNLocator(3, prune="both"))
            ax.tick_params(
                labelsize=8,
                length=2.5,
                pad=2,
                labelbottom=row == n - 1,
                labelleft=col == 0 and row != col,
            )
            if row == col:
                ax.set_yticks([])
            if row == n - 1:
                ax.set_xlabel(LABELS[j])
            if col == 0 and row > 0:
                ax.set_ylabel(LABELS[i])
            ax.spines[["right", "top"]].set_visible(False)
    handles = [
        Line2D([], [], color=color, label=name) for name, color in colors.items()
    ]
    if truth is not None:
        handles.append(
            Line2D([], [], color="#84661c", marker="+", ls="", label="Simulated truth")
        )
    fig.legend(
        handles=handles, loc="upper right", bbox_to_anchor=(0.98, 0.91), frameon=False
    )
    fig.text(
        0.96,
        0.72,
        "Solid contours  68%\nDotted contours  95%\nDiagonal  marginal density",
        ha="right",
        va="top",
        fontsize=10,
    )
    return fig


def main():
    s = Projection("R1")
    edge = json.loads((OUT / "cases.json").read_text())["density_edge"]
    figures = OUT / "figures"
    figures.mkdir(exist_ok=True)
    with PdfPages(figures / "corner_R1_all_parameters.pdf") as pdf:
        for case, suffix, focus in [
            ("real", "real", [6, 0, 5, 7]),
            (edge, "density_edge", [6, 0, 3, 4]),
        ]:
            chain, diagnostics, _ = reference("R1", case)
            if max(diagnostics["rhat"]) > 1.01 or min(diagnostics["ess"]) < 400:
                raise ValueError(f"R1 reference failed the convergence gate for {case}")
            draws = {"MCMC": chain.reshape(-1, 9)}
            for name in ("MDN", "NSF"):
                with np.load(OUT / f"R1_{name}_{case}.npz") as f:
                    draws[name] = f["v"]
            samples = {name: physical_samples(s.row, v) for name, v in draws.items()}
            for v in samples.values():
                v[:, 8] *= 100
            truth = None
            title = "KOI-97.01  ·  Real observation"
            if case != "real":
                with np.load(OUT / "independent.npz") as f:
                    truth = physical_samples(s.row, f["v"][[int(case)]])[0]
                truth[8] *= 100
                title = f"KOI-97.01 design  ·  Lower-density test case {case}"
            fig = corner(samples, truth, focus, title)
            fig.savefig(figures / f"corner_R1_{suffix}.png", dpi=170)
            plt.close(fig)
            fig = corner(samples, truth, [6, 0, 5, 7, 1, 2, 3, 4, 8], title)
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    main()
