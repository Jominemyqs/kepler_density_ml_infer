"""Conditionally update log-depth dispersion for frozen P0 NPE draws."""

import argparse
import numpy as np
import pandas as pd
from scipy.linalg import eigh
import torch
from koi97_expanded import SD_GRID, physical_samples, NAMES
from koi97_bench_neural import make_model, features, decode
from koi97_workstream_a import OUT as WORK, Projection, variant, suffix
from koi97_robust import OUT, ARCHS, SEEDS


def sd_kernel(s, y, v, grid=SD_GRID):
    """Gaussian covariance C=B+exp(2u)D; fixed conditional prior uniform in u."""

    def cov(at):
        p = v.copy()
        p[-1] = at
        mean, b, c, d = s.gaussian(p)
        return mean, np.block([[b, c], [c.T, np.diag(d)]])

    mu, B = cov(-50.0)
    _, unit = cov(0.0)
    lam, U = eigh(unit - B, B)
    r = U.T @ np.concatenate(s.independent_coordinates(y - mu))
    var = 1 + np.exp(2 * grid[:, None]) * lam.clip(0)
    return -0.5 * (np.log(var) + r * r / var).sum(1)


def conditional(s, y, v):
    l = sd_kernel(s, y, v)
    p = np.exp(l - max(l))
    area = np.r_[0, np.cumsum((p[:-1] + p[1:]) / 2)]
    return area / area[-1]


def run(start, end, update):
    s = Projection("R1")
    rows = []
    for arch in ARCHS:
        for seed in SEEDS:
            model = make_model(arch, variant(arch))
            model.load_state_dict(
                torch.load(
                    WORK / f"R1_{arch}_{variant(arch)}{suffix(True, seed)}.pt",
                    weights_only=True,
                )
            )
            model.eval()
            for i in range(start, end):
                if i == -1:
                    with np.load(WORK / "interior1.npz") as d:
                        v = d["truth"]
                        y = d["y"]
                else:
                    rng = np.random.default_rng([611785, i])
                    v = s.prior(rng)
                    y = s.simulate_pair(v, rng)[1]
                emb = s.embed(y)
                x = torch.tensor(features(s, y, emb), dtype=torch.float32)
                with torch.no_grad():
                    torch.manual_seed(27134 + max(0, i))
                    draws = decode(
                        s, emb, model(x).sample((512,)).double().numpy(), True
                    )
                qs = [0.025, 0.16, 0.50, 0.84, 0.975]
                p = physical_samples(s.row, draws)
                truth = physical_samples(s.row, v[None])[0]
                for j in (0, 1, 4, 8):
                    q = np.quantile(p[:, j], qs)
                    rows.append(
                        (
                            i,
                            arch,
                            seed,
                            NAMES[j],
                            "neural",
                            truth[j],
                            *q,
                            (p[:, j] < truth[j]).mean(),
                        )
                    )
                if update:
                    n = 96 if i < 0 else 32
                    c = np.mean([conditional(s, y, a) for a in draws[:n]], axis=0)
                    q = np.exp(np.interp(qs, c, SD_GRID))
                    rows.append(
                        (
                            i,
                            arch,
                            seed,
                            NAMES[8],
                            "conditional",
                            truth[8],
                            *q,
                            np.interp(v[8], SD_GRID, c),
                        )
                    )
                if len(rows) % 30 == 0:
                    write(rows, start, end)
    write(rows, start, end)


def write(rows, start, end):
    pd.DataFrame(
        rows,
        columns="case arch seed param method truth p025 p16 median p84 p975 rank".split(),
    ).to_csv(OUT / f"dispersion_{start}_{end}.csv", index=False)


def closure():
    s = Projection("R1")
    y = np.load(WORK / "interior1.npz")["y"]
    v = np.load(WORK / "interior1_delayed2400.npz")["v"]
    qs = [0.025, 0.16, 0.5, 0.84, 0.975]
    rows = []
    for chain in v:
        vals = chain[np.linspace(0, len(chain) - 1, 32, dtype=int)]
        c = np.mean([conditional(s, y, draw) for draw in vals], axis=0)
        rows.append(
            [*np.exp(np.interp(qs, c, SD_GRID)), *np.quantile(np.exp(chain[:, -1]), qs)]
        )
    pd.DataFrame(
        rows, columns=[prefix + str(q) for prefix in ("rb", "chain") for q in qs]
    ).to_csv(OUT / "sd_reference_closure.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("start", type=int)
    p.add_argument("end", type=int)
    p.add_argument("--update", action="store_true")
    a = p.parse_args()
    run(a.start, a.end, a.update)
