"""Evaluate against matched fixed-prior posteriors and independent prior predictive data."""

import argparse
import json
import numpy as np
import pandas as pd
import torch
from scipy.stats import kstest
from koi97_ablate import diagnostics
from koi97_bench_compare import comparisons, reference
from koi97_bench_neural import decode, encode, features, precondition, sd_cdf
from koi97_expanded import NAMES, physical_samples, orbit
from model import scaled_axis
from koi97_prior_audit import (
    OUT,
    SEED,
    SETTINGS,
    case_names,
    design,
    load_models,
    valid,
)
from koi97_models import Transit
from inventory import koi

ARCHIVE = OUT.parent / "koi97_density_scan"
SHARED = ("lower1a", "upper1a")


def wilson(k, n, z=1.96):
    c = (k + z * z / 2) / (n + z * z)
    r = z * np.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
    return c - r, c + r


@torch.no_grad()
def calibration(key):
    s = design(key)
    d = dict(np.load(OUT / key / "test.npz"))
    ranks = []
    truth = physical_samples(s.row, d["v"])
    for (arch, tag), model in load_models(key).items():
        corr = tag == "corrected"
        z, j = encode(
            s,
            d["c"],
            precondition(d["c"], d["L"]),
            sd_cdf(d["cdf"], True),
            d["v"],
            corr,
        )
        x = torch.tensor(d["x"], dtype=torch.float32)
        nll = -model(x).log_prob(torch.tensor(z, dtype=torch.float32)).numpy() - j
        for ix in range(0, len(x), 16):
            torch.manual_seed(137707 + ix)
            sample = model(x[ix : ix + 16]).sample((512,)).double().numpy()
            for m, raw in enumerate(sample.transpose(1, 0, 2)):
                i = ix + m
                emb = tuple(d[k][i] for k in ("c", "L", "ctx", "cdf"))
                v = decode(s, emb, raw, corr)
                ok = valid(s, v)
                physical = physical_samples(s.row, v)
                bhit = (
                    (physical[:, 1] >= s.raw.hi[1] - 1e-12)
                    | (physical[:, 1] <= s.raw.lo[1] + 1e-12)
                    | (v[:, 3:5] <= 1e-14).any(1)
                    | (v[:, 3:5] >= 1 - 1e-14).any(1)
                ).sum()
                q = np.quantile(physical, [0.025, 0.16, 0.5, 0.84, 0.975], axis=0)
                for k, param in enumerate(NAMES):
                    t = truth[i, k]
                    ranks.append(
                        dict(
                            setting=key,
                            arch=arch,
                            coords=tag,
                            case=i,
                            param=param,
                            rank=int((physical[:, k] < t).sum()),
                            truth=t,
                            median=q[2, k],
                            width68=q[3, k] - q[1, k],
                            c68=q[1, k] <= t <= q[3, k],
                            c95=q[0, k] <= t <= q[4, k],
                            nll=nll[i],
                            invalid=int((~ok).sum()),
                            rounded_edges=bhit,
                        )
                    )
    df = pd.DataFrame(ranks)
    df.to_csv(OUT / key / "ranks.csv.gz", index=False)
    rows = []
    for (arch, tag, p), d in df.groupby(["arch", "coords", "param"]):
        a, b = wilson(d.c68.sum(), len(d))
        rows.append(
            dict(
                setting=key,
                arch=arch,
                coords=tag,
                param=p,
                n=len(d),
                cover68=d.c68.mean(),
                lo68=a,
                hi68=b,
                cover95=d.c95.mean(),
                rank_D=kstest((d["rank"] + 0.5) / 513, "uniform").statistic,
                invalid=d.invalid.sum(),
                rounded_edges=d.rounded_edges.sum(),
                test_nll=d.nll.mean(),
            )
        )
    pd.DataFrame(rows).to_csv(OUT / key / "calibration.csv", index=False)


def load_reference(key, name):
    dest = OUT / key
    if name == "real" and key == "P0":
        v, info, src = reference("R1", "real")
        return v[:, :, :9], src
    if name in SHARED or (name == "real" and key == "P1"):
        path = ARCHIVE / f"{name}_{'old2400' if key == 'P0' else 'wide1600'}.npz"
    else:
        paths = []
        for family in ("delayed", "transport", "profile"):
            paths.extend(
                sorted(
                    dest.glob(f"{name}_{family}*.json"),
                    key=lambda x: int(x.stem.split(family)[1]),
                )
            )
        passed = [p for p in paths if json.loads(p.read_text())["passed"]]
        if not passed:
            return None, None
        path = passed[-1].with_suffix(".npz")
    info = json.loads(path.with_suffix(".json").read_text())
    if not info["passed"]:
        raise ValueError(f"unconverged {path.name}")
    with np.load(path) as d:
        return d["v" if "v" in d else "chain"], str(path.relative_to(OUT.parent))


@torch.no_grad()
def shared_draws(s, key, name):
    # Same previously published stress light curve for both density priors. No training use.
    y = np.load(ARCHIVE / f"{name}.npz")["y"]
    emb = s.embed(y)
    x = torch.tensor(features(s, y, emb), dtype=torch.float32)
    draws = {}
    for (arch, tag), m in load_models(key).items():
        torch.manual_seed(48145)
        draws[f"{arch}_{tag}_{SEED}"] = decode(
            s, emb, m(x).sample((4096,)).double().numpy(), tag == "corrected"
        )
    np.savez_compressed(OUT / key / f"shared_{name}_neural.npz", **draws)
    return draws


def quantities(s, v):
    p = physical_samples(s.row, v)
    return np.column_stack([np.log10(p[:, 0]), v[:, 0], p[:, 1:8], np.log(p[:, 8])])


def evaluate():
    refs, metrics, information, intervals = [], [], [], []
    for key in SETTINGS:
        s = design(key)
        edge = Transit(s.row, np.array([-0.20, -0.17, 0.17, 0.20]))
        edge.density_bounds = s.raw.transit.density_bounds
        prior = quantities(s, np.load(OUT / key / "train.npz")["v"])
        for name in (*case_names(key), *(SHARED if key in ("P0", "P1") else ())):
            v, src = load_reference(key, name)
            if v is None:
                continue
            p = physical_samples(s.row, v.reshape(-1, 9)).reshape(v.shape)
            rh, ess = diagnostics(p)
            assert max(rh) <= 1.01 and min(ess) >= 400
            floor = comparisons(p[:2], p[2:], 76994)
            deficits = np.array(
                [
                    1 - edge.evaluate(s.raw.names, draw)
                    for draw in v[:, ::24].reshape(-1, 9)
                ]
            )
            refs.append(
                dict(
                    setting=key,
                    case=name,
                    source=src,
                    rhat=max(rh),
                    ess=min(ess),
                    floor=floor["sw"],
                    frac_oot_edge_1ppm=(deficits[:, [0, 3]].max(1) > 1e-6).mean(),
                    frac_summary_edge_1ppm=(deficits[:, 1:3].max(1) > 1e-6).mean(),
                )
            )

            def record(method, samples):
                q = np.quantile(
                    samples.reshape(-1, 9), [0.025, 0.16, 0.5, 0.84, 0.975], axis=0
                )
                for j, param in enumerate(NAMES):
                    intervals.append(
                        dict(
                            setting=key,
                            case=name,
                            method=method,
                            param=param,
                            p025=q[0, j],
                            p16=q[1, j],
                            p50=q[2, j],
                            p84=q[3, j],
                            p975=q[4, j],
                        )
                    )

            record("MCMC", p)
            if name == "real":
                post = quantities(s, v.reshape(-1, 9))
                for j, col in enumerate(("logrho", "logrho_app", *NAMES[1:8], "ln_sd")):
                    horizons = np.quantile(prior[:, j], [0.16, 0.5, 0.84])
                    observed = np.quantile(post[:, j], [0.16, 0.5, 0.84])
                    bins = np.quantile(prior[:, j], np.linspace(0, 1, 33))
                    bins[[0, -1]] = [-np.inf, np.inf]
                    fr = np.histogram(post[:, j], bins)[0] / len(post)
                    kl = np.sum(fr[fr > 0] * np.log2(32 * fr[fr > 0]))
                    information.append(
                        dict(
                            setting=key,
                            param=col,
                            prior68=np.ptp(horizons),
                            posterior68=np.ptp(observed),
                            width_ratio=np.ptp(observed) / np.ptp(horizons),
                            binned_KL_bits=kl,
                        )
                    )
            draws = (
                shared_draws(s, key, name)
                if name in SHARED
                else dict(np.load(OUT / key / f"{name}_neural.npz"))
            )
            for label, x in draws.items():
                arch, tag, _ = label.split("_")
                ok = valid(s, x)
                if not ok.all():
                    raise ValueError(f"{key}/{name}/{label}: invalid draws {sum(~ok)}")
                physical = physical_samples(s.row, x)
                record(arch + "_" + tag, physical)
                metrics.append(
                    dict(
                        setting=key,
                        case=name,
                        arch=arch,
                        coords=tag,
                        floor=floor["sw"],
                        **comparisons(p, physical, 76994),
                    )
                )
    for name, rows in (
        ("references", refs),
        ("joint", metrics),
        ("information", information),
        ("intervals", intervals),
    ):
        pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False)
    attempts = []
    for key in SETTINGS:
        for path in sorted((OUT / key).glob("*.json")):
            d = json.loads(path.read_text())
            if "rhat" in d:
                attempts.append(
                    dict(
                        setting=key,
                        reference=path.stem,
                        rhat=max(d["rhat"]),
                        ess=min(d["ess"]),
                        passed=d["passed"],
                        seconds=d["seconds"],
                    )
                )
    pd.DataFrame(attempts).to_csv(OUT / "reference_attempts.csv", index=False)


def support():
    rows = []
    rejection = []
    for key in SETTINGS:
        s = design(key)
        rng = np.random.default_rng(815930)
        rho, b, r, scale = SETTINGS[key]
        v = np.zeros((50000, 9))
        lr = rng.uniform(*rho, len(v))
        v[:, 1] = rng.uniform(*b, len(v))
        v[:, 2] = rng.uniform(*r, len(v))
        v[:, 5:7] = rng.normal(size=(len(v), 2)) * scale
        circular, h, k, _ = orbit(s.row, v)
        apparent = lr - circular
        z_ok = (np.abs(v[:, 5:7]) < 12).all(1)
        detached = (
            scaled_axis(lr, s.row["NEA_PERIOD"]) * (1 - np.hypot(h, k)) > 1 + v[:, 2]
        )
        numerical = (apparent > s.raw.lo[0]) & (apparent < s.raw.hi[0])
        rejection.append(
            dict(
                setting=key,
                n=len(v),
                orbit_support_rejected=(~(z_ok & detached)).mean(),
                apparent_box_rejected=(z_ok & detached & ~numerical).mean(),
            )
        )
        for split in ("train", "test"):
            d = np.load(OUT / key / (split + ".npz"))
            v = d["v"]
            edge = d["edge"]
            rows.append(
                dict(
                    setting=key,
                    split=split,
                    n=len(v),
                    grazing=int((v[:, 1] > 1 - v[:, 2]).sum()),
                    summary_wing_1ppm=int((1e6 * edge[:, 1:3].max(1) > 1).sum()),
                    oot_1ppm=int((1e6 * edge[:, [0, 3]].max(1) > 1).sum()),
                    max_oot_ppm=1e6 * edge[:, [0, 3]].max(),
                    min_apparent=v[:, 0].min(),
                    max_apparent=v[:, 0].max(),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "design_support.csv", index=False)
    pd.DataFrame(rejection).to_csv(OUT / "prior_support.csv", index=False)
    base = OUT.parents[1]
    published = pd.read_csv(base / "data/catalog/original_sample.csv")
    kept = pd.read_csv(OUT.parent / "shared97/inventory.csv")
    kept["koi"] = kept.koi.str.removeprefix("KOI-").map(koi)
    df = kept[["koi", "kic", "group"]].merge(
        published[["koi", "kic", "b", "Rp/R*", "log10rhostar[kg/m^3]"]],
        on=["koi", "kic"],
        validate="one_to_one",
    )
    assert len(df) == 69
    for i, param in enumerate(("log10rhostar[kg/m^3]", "b", "Rp/R*")):
        lo, hi = SETTINGS["P0"][i]
        df[param + "_outside"] = ~df[param].between(lo, hi) & df[param].notna()
    df.to_csv(OUT / "pilot_box_audit.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["calibrate", "joint"])
    a = p.parse_args()
    if a.stage == "calibrate":
        support()
        for key in SETTINGS:
            calibration(key)
    else:
        evaluate()
