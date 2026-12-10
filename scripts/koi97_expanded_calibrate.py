"""Fit one global Gaussian base per frozen flow on an independent calibration split."""

from time import perf_counter

import torch
from koi97_expanded import OUT, Experiment, save_json
from koi97_expanded_flow import Posterior, load_split


def main():
    s = Experiment()
    for key in ("Afold", "Bfold", "Bevent"):
        start = perf_counter()
        post = Posterior(s, key, "matched")
        x, y = load_split(s.row, key, ["calibration"], True, True, s)
        with torch.no_grad():
            z = post.model(x).transform(y)
            center = z.mean(0)
            L = torch.linalg.cholesky(torch.cov(z.T))
        ck = torch.load(OUT / ("matched_" + key + ".pt"), weights_only=True)
        ck["latent"] = {"mean": center, "L": L}
        torch.save(ck, OUT / ("calibrated_" + key + ".pt"))
        save_json(
            OUT / ("calibrated_" + key + ".json"),
            {
                "n": len(x),
                "split": "calibration",
                "parent": "matched_" + key,
                "latent_mean": center.numpy(),
                "latent_cholesky": L.numpy(),
                "seconds": perf_counter() - start,
            },
        )


if __name__ == "__main__":
    main()
