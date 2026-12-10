"""Nine-parameter window transfer at the same 2048-simulation P1 training budget."""

from time import perf_counter
import numpy as np
import pandas as pd
import torch
from koi97_robust import OUT, OLD, ARCHS
from koi97_window import safe_design, injection, conditioned
from koi97_prior_audit import records
from koi97_bench_neural import make_model, fit, features, decode
from koi97_models import Transit
from koi97_expanded import physical_samples, NAMES, save_json
from koi97_robust_evaluate import getchain, bestref
from koi97_bench_compare import comparisons


def prepare(s, split):
    path = OUT / ("safe_" + split + ".npz")
    if path.exists():
        return
    t = perf_counter()
    data = []
    with np.load(OLD / "P1" / (split + ".npz")) as archive:
        truths = archive["v"]
    for i, v in enumerate(truths):
        rng = np.random.default_rng([718215 if split == "train" else 718216, i])
        y = s.simulate_pair(v, rng)[1]
        emb = s.embed(y)
        data.append((v, y, *emb, features(s, y, emb)))
    np.savez_compressed(
        path, **dict(zip("v y c L ctx cdf x".split(), map(np.asarray, zip(*data))))
    )
    save_json(
        path.with_suffix(".json"),
        dict(
            seconds=perf_counter() - t,
            n=len(truths),
            seed=718215 if split == "train" else 718216,
        ),
    )


def train(s):
    for split in ("train", "validation"):
        prepare(s, split)
    sets = [
        records(s, dict(np.load(OUT / f"safe_{split}.npz")), True)
        for split in ("train", "validation")
    ]
    for arch in ARCHS:
        if not (OUT / f"R1_{arch}_1_safewindow.pt").exists():
            fit(s, arch, 1, *sets, suffix="_safewindow", output=OUT)


@torch.no_grad()
def evaluate(s, guard):
    net = {}
    for a in ARCHS:
        for kind in ("legacy", "safe"):
            path = (
                OLD / "P1" / f"R1_{a}_1_corrected.pt"
                if kind == "legacy"
                else OUT / f"R1_{a}_1_safewindow.pt"
            )
            m = make_model(a, 1)
            m.load_state_dict(torch.load(path, weights_only=True))
            net[kind, a] = m.eval()
    rows = []
    tr = Transit(s.row, np.array([-0.20, 0.20]))
    tr.density_bounds = s.raw.transit.density_bounds
    for stress, n in ((False, 72), (True, 24)):
        for i in range(n):
            rng = np.random.default_rng([610781, i, int(stress)])
            while True:
                v = s.prior(rng)
                deficit = max(1 - tr.evaluate(s.raw.names, v))
                if not stress or deficit > 1e-6:
                    break
            raw = injection(s, v, guard, rng)
            old = conditioned(s, raw)
            s.real = s.compress(raw[s.mask] / s.baseline)
            truth = physical_samples(s.row, v[None])[0]
            for kind, obs in (("legacy", old), ("safe", s)):
                emb = obs.embed(obs.real)
                x = torch.tensor(features(obs, obs.real, emb), dtype=torch.float32)
                for a in ARCHS:
                    torch.manual_seed(64321 + i)
                    start = perf_counter()
                    draws = decode(
                        obs,
                        emb,
                        net[kind, a](x)
                        .sample((2048 if i == 0 else 512,))
                        .double()
                        .numpy(),
                        True,
                    )
                    t = perf_counter() - start
                    p = physical_samples(s.row, draws)
                    if not np.isfinite(p).all():
                        raise ValueError((kind, a, i))
                    q = np.quantile(p, [0.025, 0.16, 0.50, 0.84, 0.975], axis=0)
                    for j in (0, 1, 4, 6, 8):
                        rows.append(
                            (
                                stress,
                                i,
                                kind,
                                a,
                                NAMES[j],
                                truth[j],
                                *q[:, j],
                                (p[:, j] < truth[j]).mean(),
                                t,
                            )
                        )
                    if i == 0:
                        np.savez_compressed(
                            OUT / f"window{int(stress)}_{kind}_{a}_draws.npz", v=draws
                        )
    pd.DataFrame(
        rows,
        columns="stress case procedure arch param truth p025 p16 median p84 p975 rank seconds".split(),
    ).to_csv(OUT / "window_neural_ranks.csv", index=False)


def compare():
    s, _ = safe_design()
    rows = []
    for i in (0, 1):
        for kind in ("legacy", "safe"):
            name = f"window{i}_{kind}"
            f = bestref(name)
            if f is None:
                continue
            v = getchain(f)
            ref = physical_samples(s.row, v.reshape(-1, 9)).reshape(v.shape)
            floor = comparisons(ref[:2], ref[2:], 84485)["sw"]
            for a in ARCHS:
                nx = np.load(OUT / (name + f"_{a}_draws.npz"))["v"]
                rows.append(
                    dict(
                        case=name,
                        arch=a,
                        floor=floor,
                        **comparisons(ref, physical_samples(s.row, nx), 84485),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "window_neural_joint.csv", index=False)


if __name__ == "__main__":
    import sys

    if "--compare" in sys.argv:
        compare()
    else:
        s, guard = safe_design()
        train(s)
        evaluate(s, guard)
