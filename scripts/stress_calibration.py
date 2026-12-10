"""Paired, seeded stress tests of the frozen three-parameter checkpoint."""

import numpy as np
import torch
from astropy.io import fits
from archive import ROOT, write
from photometry import offset, bkjd
from model import Simulator, LOW, HIGH
from pilot import Estimator, draw, OUT as PILOT
from followup import DATA, OUT


def noise_blocks():
    d = np.load(DATA / "folded.npz")
    dt = float(d["cadence"])
    period = float(d["period"])
    t0 = float(d["t0"])
    edges = np.linspace(-0.18, 0.18, 61)
    blocks = []
    for p in sorted((ROOT / "data/raw/9141746").glob("*.fits")):
        with fits.open(p) as h:
            a = h[1].data
            t = bkjd(h[1].header, a["TIME"])
            f = a["SAP_FLUX"].astype(float)
            e = a["SAP_FLUX_ERR"].astype(float)
            valid = np.isfinite(t + f + e) & (e > 0) & (a["SAP_QUALITY"] == 0)
            valid &= abs(offset(t, 132.1455, 2.85188338)) > 2.666 / 48 + dt
            # Non-overlapping off-transit windows, halfway between primary events.
            phase = offset(t, t0 + period / 2, period)
            valid &= abs(phase) < 0.43
            cycles = np.round((t[valid] - t0 - period / 2) / period)
            for n in np.unique(cycles):
                select = cycles == n
                x = phase[valid][select]
                y = f[valid][select]
                err = e[valid][select]
                outer = abs(x) > 0.18
                if min(sum(x < -0.18), sum(x > 0.18)) < 4:
                    continue
                trend = np.polyval(
                    np.polyfit(x[outer], y[outer], 1, w=1 / err[outer]), x
                )
                bins = np.searchsorted(edges, x) - 1
                inside = (bins >= 0) & (bins < 60)
                w = (trend[inside] / err[inside]) ** 2
                blocks.append(
                    [
                        np.bincount(
                            bins[inside],
                            weights=w * (y[inside] / trend[inside] - 1),
                            minlength=60,
                        ),
                        np.bincount(bins[inside], weights=w, minlength=60),
                    ]
                )
    return np.array(blocks)


def run():
    rng = np.random.default_rng(994)
    s = Simulator()
    net = Estimator()
    net.load_state_dict(torch.load(PILOT / "checkpoint.pt"))
    net.eval()
    bank = noise_blocks()
    records = []
    ld = list(s.p.u)
    for i in range(100):
        th = rng.uniform(LOW, HIGH)
        model = s.curve(th)
        total = bank[rng.integers(len(bank), size=152)].sum(axis=0)
        assert np.all(total[1] > 0)
        noise = total[0] / total[1]
        white = rng.normal(0, s.error)
        grazing = th.copy()
        grazing[1] = 1 - 0.5 * th[2]
        s.p.u = [0.65, 0.15]
        alternate = s.curve(th)
        s.p.u = ld
        for label, t, x in [
            ("matched", th, model + white),
            ("empirical", th, model + noise),
            ("half_snr", th, model + 2 * noise),
            ("double_snr", th, model + 0.5 * noise),
            ("limb_shift", th, alternate + white),
            ("grazing", grazing, s.curve(grazing) + white),
        ]:
            draws = draw(net, s, x, rng, 1000)
            q = np.quantile(draws, [0.16, 0.5, 0.84], axis=0)
            inside = (q[0] <= t) & (t <= q[2])
            records.append(
                dict(
                    trial=i,
                    scenario=label,
                    blocks=len(bank),
                    rho_cover=int(inside[0]),
                    b_cover=int(inside[1]),
                    r_cover=int(inside[2]),
                    density_median_over_true=10 ** (q[1, 0] - t[0]),
                )
            )
    write(OUT / "stress_trials.csv", records)
    summary = []
    for label in dict.fromkeys(r["scenario"] for r in records):
        rs = [r for r in records if r["scenario"] == label]
        summary.append(
            dict(
                scenario=label,
                **{
                    k: np.mean([r[k] for r in rs])
                    for k in ("rho_cover", "b_cover", "r_cover")
                },
                median_density_ratio=np.median(
                    [r["density_median_over_true"] for r in rs]
                ),
            )
        )
    write(OUT / "stress_summary.csv", summary)


if __name__ == "__main__":
    run()
