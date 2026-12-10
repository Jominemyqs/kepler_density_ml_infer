"""Compare every frozen seed with the same diagnosed R1 reference and draw corners."""

import argparse
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from koi97_bench_compare import comparisons, reference
from koi97_bench_corners import corner
from koi97_expanded import NAMES, physical_samples
from koi97_workstream_a import (
    OUT,
    ARCHIVE,
    CASES,
    SEEDS,
    STRATA,
    Projection,
    suffix,
    conflict,
    samples,
)


def get_reference(name):
    files = sorted(
        OUT.glob(f"{name}_ref*.json"), key=lambda p: int(p.stem.split("_ref")[1])
    )
    for family in ("delayed", "refresh"):
        files.extend(
            sorted(
                OUT.glob(f"{name}_{family}*.json"),
                key=lambda p: int(p.stem.split("_" + family)[1]),
            )
        )
    if not files:
        raise ValueError("Missing reference: " + name)
    path = files[-1]
    info = json.loads(path.read_text())
    if not info["passed"]:
        raise ValueError("Reference requires more sampling: " + name)
    return np.load(path.with_suffix(".npz"))["v"], info, path.stem


def get_case(s, name):
    if name == "dev345":
        with np.load(ARCHIVE / "independent.npz") as d:
            y, truth = d["y"][345, 1], d["v"][345]
        ref, info, source = reference("R1", "345")
        emb = s.embed(y)
        neural = {
            arch + suffix(c, k): samples(s, y, emb, arch, c, k)
            for arch in ("MDN", "NSF")
            for c in (False, True)
            for k in SEEDS
        }
    else:
        with np.load(OUT / (name + ".npz")) as d:
            y, truth = d["y"], d["truth"]
        with np.load(OUT / (name + "_neural.npz")) as d:
            neural = dict(d)
        ref, info, source = get_reference(name)
        emb = s.embed(y)
    return truth, emb, ref, info, source, neural


def evaluate():
    s = Projection("R1")
    diagnostics = []
    results = []
    intervals = []
    design = []
    for name in ["dev345", *CASES]:
        truth, emb, ref, info, source, neural = get_case(s, name)
        p = physical_samples(s.row, ref.reshape(-1, 9)).reshape(ref.shape)
        phys_truth = physical_samples(s.row, truth[None])[0]
        ref_flat = p.reshape(-1, 9)
        rconf = conflict(s, emb, ref.reshape(-1, 9))
        refq = np.quantile(ref_flat, [0.16, 0.5, 0.84], axis=0)
        floor = comparisons(p[:2], p[2:], 91072)
        diagnostics.append(
            dict(
                case=name,
                source=source,
                rhat=max(info["rhat"]),
                ess=min(info["ess"]),
                accept=np.mean(info["accept"]),
                sw_floor=floor["sw"],
                sw_floor_mc=floor["sw_mc_sd"],
            )
        )
        design.append(
            dict(
                case=name,
                fit_A=emb[0][0],
                fit_sigma_A=np.linalg.norm(emb[1][0]),
                reference_sd_A=ref[:, :, 0].std(),
                ref_conflict=rconf,
                **dict(zip(NAMES, phys_truth)),
            )
        )

        def record(method, corrected, seed, phys):
            q = np.quantile(phys, [0.025, 0.16, 0.5, 0.84, 0.975], axis=0)
            for j, param in enumerate(NAMES):
                intervals.append(
                    dict(
                        case=name,
                        arch=method,
                        corrected=corrected,
                        seed=seed,
                        param=param,
                        truth=phys_truth[j],
                        rank=np.mean(phys[:, j] < phys_truth[j]),
                        **dict(zip(["p025", "p16", "median", "p84", "p975"], q[:, j])),
                    )
                )

        record("MCMC", False, 0, ref_flat)
        for arch in ("MDN", "NSF"):
            for seed in SEEDS:
                for corrected in (False, True):
                    v = neural[arch + suffix(corrected, seed)]
                    pp = physical_samples(s.row, v)
                    row = comparisons(p, pp, 91072)
                    cf = conflict(s, emb, v)
                    results.append(
                        dict(
                            case=name,
                            stratum=name[:-1] if name in CASES else "development",
                            arch=arch,
                            seed=seed,
                            corrected=corrected,
                            conflict=cf,
                            ref_conflict=rconf,
                            conflict_error=abs(cf - rconf),
                            q2_shift=(np.median(pp[:, 4]) - refq[1, 4])
                            / ((refq[2, 4] - refq[0, 4]) / 2),
                            sd_A=v[:, 0].std(),
                            q2_at_edge=np.mean(pp[:, 4] > 0.999),
                            numerical_box_edges=int(np.any((v<=s.raw.lo)|(v>=s.raw.hi),axis=1).sum()),
                            **row,
                        )
                    )
                    record(arch, corrected, seed, pp)
    df = pd.DataFrame(results)
    df.to_csv(OUT / "joint_metrics.csv", index=False)
    pd.DataFrame(intervals).to_csv(OUT / "physical_intervals.csv", index=False)
    diag = pd.DataFrame(diagnostics).set_index("case")
    diag.to_csv(OUT / "convergence.csv")
    pd.DataFrame(design).to_csv(OUT / "cases.csv", index=False)
    pivot = df.pivot(
        index=["case", "stratum", "arch", "seed"],
        columns="corrected",
        values=["sw", "conflict_error"],
    )
    paired = pd.DataFrame(
        dict(
            delta_sw=pivot["sw"][True] - pivot["sw"][False],
            delta_conflict_error=pivot["conflict_error"][True]
            - pivot["conflict_error"][False],
        )
    ).reset_index()
    paired.to_csv(OUT / "paired_changes.csv", index=False)
    rows = []
    for arch in ("MDN", "NSF"):
        for stratum in STRATA:
            sub = paired[(paired.stratum == stratum) & (paired.arch == arch)]
            med = sub.groupby("case")[["delta_sw", "delta_conflict_error"]].median()
            sw_improved = int((med.delta_sw < 0).sum())
            conflict_delta = med.delta_conflict_error.median()
            sw_delta = med.delta_sw.median()
            noise = diag.loc[med.index, "sw_floor"].median()
            passed = (
                (sw_improved >= 2 and conflict_delta < 0)
                if stratum != "interior"
                else sw_delta <= noise
            )
            rows.append(
                dict(
                    arch=arch,
                    stratum=stratum,
                    cases=len(med),
                    sw_improved=sw_improved,
                    sw_delta=sw_delta,
                    conflict_error_delta=conflict_delta,
                    split_floor=noise,
                    passed=bool(passed),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "gate.csv", index=False)


def plots():
    s = Projection("R1")
    figdir = OUT / "figures"
    figdir.mkdir(exist_ok=True)
    colors = {"Matched MCMC": "#222222", "Original": "#b95b34", "Corrected": "#167493"}
    with PdfPages(figdir / "blind_corners.pdf") as pdf:
        for name in ["dev345", *CASES]:
            truth, emb, ref, info, source, neural = get_case(s, name)
            truth = physical_samples(s.row, truth[None])[0]
            truth[-1] *= 100
            for arch in ("MDN", "NSF"):
                draws = {
                    key: physical_samples(s.row, x)
                    for key, x in [
                        ("Matched MCMC", ref.reshape(-1, 9)),
                        ("Original", neural[arch + suffix(False, SEEDS[0])]),
                        ("Corrected", neural[arch + suffix(True, SEEDS[0])]),
                    ]
                }
                for v in draws.values():
                    v[:, -1] *= 100
                title = f"{name}  ·  {arch}  ·  seed {SEEDS[0]}"
                fig = corner(draws, truth, [6, 0, 3, 4], title, colors)
                if (
                    name in ("dev345", "lower3", "upper3", "interior1")
                    and arch == "NSF"
                ):
                    fig.savefig(figdir / f"{name}_NSF.png", dpi=130)
                pdf.savefig(fig)
                plt.close(fig)
                fig = corner(draws, truth, [6, 0, 5, 7, 1, 2, 3, 4, 8], title, colors)
                pdf.savefig(fig)
                plt.close(fig)
    paired_plot(figdir, colors)


def paired_plot(figdir, colors):
    metrics = pd.read_csv(OUT / "joint_metrics.csv").query('stratum!="development"')
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.8), layout="constrained", sharex=True)
    for arch, ax in zip(("MDN", "NSF"), axes):
        for j, name in enumerate(CASES):
            g = metrics[(metrics.arch == arch) & (metrics.case == name)].pivot(
                index="seed", columns="corrected", values="sw"
            )
            for i, (_, row) in enumerate(g.iterrows()):
                xx = j + (i - 1) * 0.045
                ax.plot(
                    [xx - 0.17, xx + 0.17],
                    [row.loc[False], row.loc[True]],
                    color=".68",
                    lw=0.85,
                )
                ax.scatter(xx - 0.17, row.loc[False], color=colors["Original"], s=15)
                ax.scatter(xx + 0.17, row.loc[True], color=colors["Corrected"], s=15)
        ax.set_yscale("log")
        ax.set_ylabel(f"{arch}  ·  SW distance")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_title(
        "Paired training seeds  ·  original (orange) and corrected (blue)"
    )
    axes[1].set_xticks(range(len(CASES)), CASES, rotation=25, ha="right")
    fig.savefig(figdir / "paired_joint_error.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["metrics", "plots"])
    if p.parse_args().stage == "metrics":
        evaluate()
    else:
        plots()
