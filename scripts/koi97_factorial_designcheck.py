"""Measure residual SNR differences after conditioning on nuisance covariance."""

import json

import numpy as np
import pandas as pd
from koi97_expanded import NAMES, physical_samples
from koi97_factorial import OUT, experiment, item, loadset
from scipy.linalg import cho_factor, cho_solve


def audit():
    s = experiment()
    d = loadset("geometry")
    rows = []
    for i in range(len(d["v"])):
        obs = item(d, i)
        v = obs["v"]
        mean, B, C, V = s.gaussian(v)
        f, c = s.independent_coordinates(mean - 1)
        res = f - C @ (c / V)
        # Mahalanobis length of the mean signal using the true in-transit covariance.
        S = B - (C / V) @ C.T
        snr2 = np.sum(c * c / V) + res @ cho_solve(cho_factor(S, lower=True), res)
        rows.append(
            dict(
                case=obs["case"],
                group=obs["group"],
                block=int(obs["block"]),
                formal_snr=obs["snr"],
                r1_covariance_snr=np.sqrt(snr2),
                grazing_margin=1 - v[1] - v[2],
                **dict(zip(NAMES, physical_samples(s.row, v[None])[0])),
            )
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "matched_design.csv", index=False)
    by_block = frame[frame.group == "NI"].set_index("block").formal_snr
    choices = []
    for side in (0, 1):
        candidates = by_block[(by_block.index >= 2) & (by_block.index % 2 == side)]
        choices.append(int(abs(np.log(candidates / by_block.median())).idxmin()))
    assert choices == [6, 7]
    plan = {
        "reason": "Original two reference quartets have formal SNR 2848 and 3069. Supplemental test selected from realized design, before reviewing any fresh MCMC result.",
        "rule": "On each boundary side, choose the unused block closest to the overall median formal SNR in log space.",
        "blocks": choices,
        "thresholds": "All original acceptance and scoring gates retained; report primary and supplemental separately.",
    }
    path = OUT / "supplement.json"
    if path.exists():
        assert json.loads(path.read_text()) == plan
    else:
        path.write_text(json.dumps(plan, indent=2))


if __name__ == "__main__":
    audit()
