"""Posterior distances, physical intervals, held-case calibration and reference stability."""

import json
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import ks_2samp
from koi97_expanded import NAMES, physical_samples
from koi97_projection import Projection, OUT


def info(path):
    return json.loads(path.read_text())


def reference(rep, case):
    if rep == "full" and case == "real":
        base = OUT.parent / "koi97_model_diagnostics/event_noise"
        a = np.load(str(base) + "_chain.npz")["chain"][:, :, :9]
        d = info(base.with_suffix(".json"))
        return a, d, str(base.relative_to(OUT.parent))
    f = OUT / f"chain_{rep}_{case}"
    files = sorted(
        OUT.glob(f.name + "_z*.json"), key=lambda x: int(x.stem.rsplit("z", 1)[1])
    )
    for family in ("mixed", "transport"):
        files.extend(
            sorted(
                OUT.glob(f.name + "_" + family + "*.json"),
                key=lambda x: int(x.stem.rsplit(family, 1)[1]),
            )
        )
    chosen = files[-1] if files else f.with_suffix(".json")
    if not chosen.exists():
        return None
    return np.load(chosen.with_suffix(".npz"))["chain"], info(chosen), chosen.stem


def block_sample(chain, rng, n):
    """Quarter-chain clusters retain autocorrelation inside contiguous blocks."""
    C, T, D = chain.shape
    block = max(8, min(64, T // 20))
    count = (n + block - 1) // block
    groups = rng.integers(C, size=count)
    starts = rng.integers(T - block + 1, size=count)
    return chain[groups[:, None], starts[:, None] + np.arange(block)].reshape(-1, D)[:n]


def comparisons(ref, other, seed):
    # Fixed reference metric for all estimators on this case. Preserve both ridges.
    rng = np.random.default_rng(seed)

    def coordinates(p):
        x = p.copy()
        x[..., 0] = np.log10(x[..., 0])
        x[..., -1] = np.log(x[..., -1])
        return x

    flat = ref.reshape(-1, 9)
    center = coordinates(flat).mean(0)
    cov = np.cov(coordinates(flat).T)
    L = np.linalg.cholesky(cov)
    W = np.linalg.inv(L).T
    dirs = rng.normal(size=(64, 9))
    dirs /= np.linalg.norm(dirs, axis=1)[:, None]

    def white(x):
        return (coordinates(x) - center) @ W

    def metric(a, b):
        a, b = white(a), white(b)
        A = np.sort(a @ dirs.T, axis=0)
        B = np.sort(b @ dirs.T, axis=0)
        return np.abs(A - B).mean()

    def pick(x, n):
        if x.ndim == 3:
            return block_sample(x, rng, n)
        return x[rng.integers(len(x), size=n)]

    # MC spread from block-bootstrap draws of chain(s), not across new observations.
    sw = np.array([metric(pick(ref, 1024), pick(other, 1024)) for _ in range(24)])
    x = white(pick(ref, 1000))
    y = white(pick(other, 1000))
    en = 2 * cdist(x, y).mean() - cdist(x, x).mean() - cdist(y, y).mean()
    other = other.reshape(-1, 9)
    q = np.quantile(flat, [0.16, 0.5, 0.84], axis=0)
    shift = (np.median(other, axis=0) - q[1]) / ((q[2] - q[0]) / 2)
    row = dict(
        sw=sw.mean(),
        sw_mc_sd=sw.std(ddof=1),
        energy=en,
        max_abs_shift=max(abs(shift)),
        largest_param=NAMES[np.argmax(abs(shift))],
        rho_shift=shift[0],
        sd_shift=shift[8],
    )
    for label, i, j in (("rho_k", 0, 6), ("epoch_h", 7, 5)):
        row["corr_" + label] = np.corrcoef(other[:, i], other[:, j])[0, 1]
        row["refcorr_" + label] = np.corrcoef(flat[:, i], flat[:, j])[0, 1]
        row["ridge_ks_" + label] = ks_2samp(flat[:, j], other[:, j]).statistic
        qj = np.quantile(flat[:, j], [0.25, 0.5, 0.75])
        mass = np.bincount(np.searchsorted(qj, other[:, j]), minlength=4) / len(other)
        row["ridge_quartile_maxerr_" + label] = max(abs(mass - 0.25))
        # Compare transverse residuals within equal-reference-mass pieces of the ridge.
        mean, scale = flat[:, j].mean(), flat[:, j].std()
        poly = np.polynomial.Polynomial.fit((flat[:, j] - mean) / scale, flat[:, i], 3)

        def residual(p):
            return p[:, i] - poly((p[:, j] - mean) / scale)

        xr, yr = residual(flat), residual(other)
        offsets = []
        for group in range(4):
            a = xr[np.searchsorted(qj, flat[:, j]) == group]
            b = yr[np.searchsorted(qj, other[:, j]) == group]
            if len(b):
                offsets.append(
                    (np.median(b) - np.median(a))
                    / (np.diff(np.quantile(a, [0.16, 0.84]))[0] / 2)
                )
        row["transverse_max_shift_" + label] = max(abs(np.asarray(offsets)))
    ref_r2 = (white(flat) ** 2).sum(1)
    other_r2 = (white(other) ** 2).sum(1)
    for pc in (0.50, 0.90):
        row["ellipsoid_mass_" + str(int(pc * 100))] = np.mean(
            other_r2 <= np.quantile(ref_r2, pc)
        )
    return row


def main():
    s = Projection("R1")
    cases = info(OUT / "cases.json")
    diagnostics = []
    intervals = []
    distances = []
    truth_records = []
    from koi97_bench_evaluate import predictive
    from koi97_bench_reference import observations

    designs = {rep: Projection(rep) for rep in ("R0", "R1")}
    case_design = []
    predictive_rows = []
    testdata = np.load(OUT / "independent.npz")
    for label, case in cases.items():
        refs = {}
        if case != "real":
            truth = (
                np.load(OUT / "test.npz")["v"][0]
                if case == "legacy"
                else testdata["v"][int(case)]
            )
            phys = physical_samples(s.row, truth[None, :])[0]
            shape = s.compress(s.mean_curve(truth))[: s.nb]
            case_design.append(
                dict(
                    label=label,
                    case_id=case,
                    ecc=np.hypot(*phys[5:7]),
                    theoretical_fold_snr=np.linalg.norm((1 - shape) / s.err),
                    **dict(zip(NAMES, phys)),
                )
            )
        for rep in ("R0", "R1", "full"):
            rec = reference(rep, case)
            if rec is None:
                continue
            v, d, source = rec
            p = physical_samples(s.row, v.reshape(-1, 9)).reshape(v.shape)
            rh = max(d["rhat"])
            ess = min(d["ess"])
            chain_median = np.median(p, axis=1)
            q = np.quantile(p, [0.16, 0.84], axis=(0, 1))
            spread = np.ptp(chain_median, axis=0) / ((q[1] - q[0]) / 2)
            ok = rh <= 1.01 and ess >= 400
            diagnostics.append(
                dict(
                    case=label,
                    rep=rep,
                    source=source,
                    rhat=rh,
                    min_ess=ess,
                    max_chain_median_span=max(spread),
                    accept=np.mean(d.get("accept", np.nan)),
                    qualified=ok,
                    seconds=d.get("seconds", d.get("sample_and_check_seconds")),
                )
            )
            refs[rep] = p, ok
            if rep != "full":
                design = designs[rep]
                y = observations(design, case)
                rng = np.random.default_rng(90712)
                vv = v.reshape(-1, 9)
                vals = np.array(
                    [
                        predictive(design, draw, y, rng)
                        for draw in vv[rng.integers(len(vv), size=128)]
                    ]
                )
                for method in ("MCMC", "MDN", "NSF"):
                    obs = (
                        vals
                        if method == "MCMC"
                        else np.load(OUT / f"{rep}_{method}_{case}.npz")["ppc"]
                    )
                    predictive_rows.append(
                        dict(
                            case=label,
                            rep=rep,
                            method=method,
                            n=len(obs),
                            wing_chi=obs[:, 0].mean(),
                            event_chi=obs[:, 1].mean(),
                            wing_tail=obs[:, 2].mean(),
                            event_tail=obs[:, 3].mean(),
                        )
                    )

        def store(rep, m, p):
            quant = np.quantile(
                p.reshape(-1, 9), [0.025, 0.16, 0.5, 0.84, 0.975], axis=0
            )
            for name, values in zip(NAMES, quant.T):
                intervals.append(
                    dict(
                        case=label,
                        rep=rep,
                        method=m,
                        param=name,
                        **dict(zip(["p025", "p16", "median", "p84", "p975"], values)),
                    )
                )
            if label != "real":
                vtrue = (
                    np.load(OUT / "test.npz")["v"][0]
                    if label == "legacy"
                    else testdata["v"][int(case)]
                )
                truth = physical_samples(s.row, vtrue[None, :])[0]
                ranks = (p.reshape(-1, 9) < truth).mean(0)
                for name, t, rank in zip(NAMES, truth, ranks):
                    truth_records.append(
                        dict(
                            case=label,
                            rep=rep,
                            method=m,
                            param=name,
                            truth=t,
                            rank=rank,
                        )
                    )

        for rep, (p, ok) in refs.items():
            store(rep, "MCMC", p)
            row = comparisons(p[:2], p[2:], 41440)
            distances.append(
                dict(
                    case=label, rep=rep, comparison="chain_halves", qualified=ok, **row
                )
            )
            if rep == "full":
                continue
            for method in ("MDN", "NSF"):
                draws = np.load(OUT / f"{rep}_{method}_{case}.npz")["v"]
                pp = physical_samples(s.row, draws)
                store(rep, method, pp)
                distances.append(
                    dict(
                        case=label,
                        rep=rep,
                        comparison=method,
                        qualified=ok,
                        **comparisons(p, pp, 41440),
                    )
                )
            if "full" in refs:
                f, qualified = refs["full"]
                distances.append(
                    dict(
                        case=label,
                        rep=rep,
                        comparison="vs_full",
                        qualified=ok and qualified,
                        **comparisons(f, p, 41440),
                    )
                )
        if "R0" in refs and "R1" in refs:
            p, a = refs["R0"]
            q, b = refs["R1"]
            distances.append(
                dict(
                    case=label,
                    rep="R1",
                    comparison="vs_R0",
                    qualified=a and b,
                    **comparisons(p, q, 41440),
                )
            )
    for label, rows in [
        ("posterior_intervals", intervals),
        ("joint_distances", distances),
        ("matched_case_ranks", truth_records),
        ("reference_diagnostics", diagnostics),
        ("case_design", case_design),
        ("case_predictive", predictive_rows),
    ]:
        pd.DataFrame(rows).to_csv(OUT / (label + ".csv"), index=False)


if __name__ == "__main__":
    main()
