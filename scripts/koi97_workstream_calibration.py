"""Ancillary prior-predictive calibration on new observations after freezing."""

import numpy as np
import pandas as pd
import torch
from koi97_bench_neural import features, make_model, decode
from koi97_expanded import physical_samples, NAMES
from koi97_workstream_a import OUT, SEEDS, Projection, variant, suffix


@torch.no_grad()
def main():
    if not (OUT / "frozen.json").exists():
        raise ValueError("freeze models first")
    s = Projection("R1")
    truths = []
    contexts = []
    embeddings = []
    for i in range(256):
        rng = np.random.default_rng([930716, i])
        v = s.prior(rng)
        base, d = s.simulate_flux(v, rng)
        y = s.compress(base + np.exp(v[-1]) * d)
        emb = s.embed(y)
        truths.append(v)
        contexts.append(features(s, y, emb))
        embeddings.append(emb)
    truths = np.array(truths)
    physical = physical_samples(s.row, truths)
    X = torch.tensor(np.array(contexts), dtype=torch.float32)
    rows = []
    for arch in ("MDN", "NSF"):
        for seed in SEEDS:
            for corrected in (False, True):
                tag = arch + suffix(corrected, seed)
                model = make_model(arch, variant(arch))
                model.load_state_dict(
                    torch.load(
                        OUT / f"R1_{arch}_{variant(arch)}{suffix(corrected, seed)}.pt",
                        weights_only=True,
                    )
                )
                model.eval()
                for first in range(0, len(X), 16):
                    dist = model(X[first : first + 16])
                    torch.manual_seed(13173 + first)
                    draws = dist.sample((512,)).double().numpy()
                    for j, i in enumerate(range(first, first + 16)):
                        emb = embeddings[i]
                        v = decode(s, emb, draws[:, j], corrected)
                        p = physical_samples(s.row, v)
                        if not np.isfinite(p).all():
                            raise FloatingPointError(tag)
                        q = np.quantile(p, [0.025, 0.16, 0.5, 0.84, 0.975], axis=0)
                        for k, param in enumerate(NAMES):
                            t = physical[i, k]
                            rows.append(
                                dict(
                                    case=i,
                                    arch=arch,
                                    seed=seed,
                                    corrected=corrected,
                                    param=param,
                                    rank=(p[:, k] < t).sum(),
                                    truth=t,
                                    median=q[2, k],
                                    width68=q[3, k] - q[1, k],
                                    cover68=q[1, k] <= t <= q[3, k],
                                    cover95=q[0, k] <= t <= q[4, k],
                                )
                            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "prior_predictive.csv.gz", index=False)
    df.groupby(["arch", "seed", "corrected", "param"])[
        ["cover68", "cover95"]
    ].mean().to_csv(OUT / "coverage.csv")


if __name__ == "__main__":
    main()
