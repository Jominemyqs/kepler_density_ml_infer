"""Fresh lower-edge Workstream-A transfer: frozen P0 models, fresh original-prior MCMC."""

import argparse
import numpy as np
import pandas as pd
import torch
from koi97_robust import OUT, ARCHS, SEEDS
from koi97_workstream_a import OUT as WORK, Projection, variant, suffix
from koi97_bench_neural import make_model, features, decode
from koi97_expanded import orbit, physical_samples
from koi97_bench_compare import comparisons
from koi97_workstream_delayed import run


def main(steps, metrics):
    s = Projection("R1")
    name = "p0low"
    file = OUT / (name + ".npz")
    if not file.exists():
        rng = np.random.default_rng(611812)
        while True:
            v = s.prior(rng)
            if orbit(s.row, v)[0] < 2.13 and v[0] < 2.1:
                break
        y = s.simulate_pair(v, rng)[1]
        np.savez(file, v=v, y=y)
    y = np.load(file)["y"]
    emb = s.embed(y)
    x = torch.tensor(features(s, y, emb), dtype=torch.float32)
    draws = {}
    with torch.no_grad():
        for arch in ARCHS:
            for seed in SEEDS:
                model = make_model(arch, variant(arch))
                model.load_state_dict(
                    torch.load(
                        WORK / f"R1_{arch}_{variant(arch)}{suffix(True, seed)}.pt",
                        weights_only=True,
                    )
                )
                torch.manual_seed(81577)
                draws[f"{arch}_corrected_{seed}"] = decode(
                    s, emb, model(x).sample((2048,)).double().numpy(), True
                )
    np.savez_compressed(OUT / (name + "_neural.npz"), **draws)
    if not metrics:
        return run(s, name, steps, directory=OUT, case_index=19234)
    from koi97_robust_evaluate import bestref, getchain

    f = bestref(name)
    if f is None:
        return
    v = getchain(f)
    p = physical_samples(s.row, v.reshape(-1, 9)).reshape(v.shape)
    floor = comparisons(p[:2], p[2:], 17812)["sw"]
    pd.DataFrame(
        [
            dict(
                method=k,
                floor=floor,
                **comparisons(p, physical_samples(s.row, a), 17812),
            )
            for k, a in draws.items()
        ]
    ).to_csv(OUT / "p0low_metrics.csv", index=False)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--steps", type=int, default=2000)
    a.add_argument("--metrics", action="store_true")
    b = a.parse_args()
    main(b.steps, b.metrics)
