"""Real-object rare tails by reversible MCMC umbrellas in physical log density.

Every ensemble uses exactly the production wide likelihood, with known
exp(t * (log10(rho)-2.37)) bias. Recover the zero-tilt target in postprocessing.
"""

import json
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logsumexp

from koi97_density_scan import OUT, OLD, Projection
from koi97_density_metrics import latest
from koi97_expanded import orbit, save_json

TILTS = np.array([-120, -90, -60, -30, 0, 30])
PIVOT = 2.37


def estimate(all_values):
    values = [x.ravel() - PIVOT for x in all_values]
    f = [0.0]
    overlaps = []
    for a, b, d in zip(values, values[1:], np.diff(TILTS)):

        def score(z):
            return expit(d * a - z).mean() - expit(z - d * b).mean()

        diff = brentq(score, -100, 100)
        f.append(f[-1] + diff)
        overlaps.append(2 * expit(d * a - diff).mean())
    f = np.array(f) - f[4]
    x = np.concatenate(values)
    logmix = logsumexp(
        np.log([len(v) for v in values])[:, None]
        + TILTS[:, None] * x[None, :]
        - f[:, None],
        axis=0,
    )
    w = np.exp(-logmix - logsumexp(-logmix))
    low = x + PIVOT < OLD[0]
    plow = w[low].sum()
    # Markov inequality and the estimated exact-model moment generating function.
    upper_bound = np.exp(f[-1] - TILTS[-1] * (OLD[1] - PIVOT))
    return plow, upper_bound, f, overlaps


def main():
    s = Projection("R1")
    values = []
    rows = []
    for t in TILTS:
        if t:
            paths = sorted(
                OUT.glob(f"real_tilt{t}_*.json"),
                key=lambda p: int(p.stem.split("_")[-1]),
            )
            info = json.loads(paths[-1].read_text())
            chain = np.load(paths[-1].with_suffix(".npz"))["v"]
        else:
            chain, info, _ = latest("real", "wide")
        assert info["passed"], (t, info["rhat"], info["ess"])
        lr = orbit(s.row, chain)[0]
        values.append(lr)
        rows.append(
            dict(
                tilt=t,
                range=np.quantile(lr, [0.025, 0.5, 0.975]),
                lower_hits=(lr < OLD[0]).sum(),
                upper_hits=(lr > OLD[1]).sum(),
                rhat=max(info["rhat"]),
                ess=min(info["ess"]),
            )
        )
    low, upper, f, overlap = estimate(values)
    if min(overlap) < 0.10:
        raise ValueError("poor overlap between neighboring umbrellas")
    rng = np.random.default_rng(183619)
    reps = []
    for _ in range(180):
        # Independent-block bootstrap of whole contiguous 64-step blocks across chains.
        boot = []
        for v in values:
            blocks = v[:, : v.shape[1] // 64 * 64].reshape(-1, 64)
            boot.append(blocks[rng.integers(len(blocks), size=len(blocks))])
        reps.append(estimate(boot)[:2])
    ci = np.quantile(reps, [0.025, 0.975], axis=0)
    check = []
    for t, v, lf in zip(TILTS, values, f):
        x = (v - PIVOT).ravel()
        mask = x + PIVOT < OLD[0]
        check.append(
            float(np.exp(lf + logsumexp(-t * x[mask]) - np.log(len(x))))
            if mask.any()
            else 0.0
        )
    save_json(
        OUT / "real_bridge.json",
        dict(
            ensembles=rows,
            adjacent_overlap=overlap,
            lower=low,
            lower_mc95=ci[:, 0],
            upper_chernoff=upper,
            upper_bound_mc95=ci[:, 1],
            logZ=f,
            per_ensemble_lower=check,
            block=64,
            reps=180,
        ),
    )


if __name__ == "__main__":
    main()
