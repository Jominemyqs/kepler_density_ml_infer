"""Coordinates and weighted sliced Wasserstein comparisons for one fixed reference."""

import numpy as np
from koi97_bench_compare import block_sample
from koi97_expanded import physical_samples


def coordinates(p):
    x = p.copy()
    x[..., 0] = np.log10(x[..., 0])
    x[..., 8] = np.log(x[..., 8])
    return x


def quantiles(x, w, levels):
    x = np.asarray(x)
    if w is None:
        return np.quantile(x, levels, axis=0)
    keep = w > 0
    x = x[keep]
    w = w[keep]
    if x.ndim == 1:
        x = x[:, None]
    out = []
    for col in x.T:
        order = np.argsort(col)
        cdf = np.cumsum(w[order])
        cdf /= cdf[-1]
        out.append(col[order[np.searchsorted(cdf, levels).clip(max=len(col) - 1)]])
    return np.asarray(out).T


class Reference:
    def __init__(self, s, chain):
        self.raw = chain
        self.physical = physical_samples(s.row, chain.reshape(-1, 9)).reshape(
            chain.shape
        )
        p = self.physical
        self.interval = np.quantile(p.reshape(-1, 9), [0.16, 0.5, 0.84], axis=0)
        a = coordinates(p)
        rng = np.random.default_rng(481127)
        self.levels = (np.arange(512) + 0.5) / 512
        self.metrics = []
        for subset in (np.arange(9), np.array([0, 1, 2, 4, 8])):
            pts = a[..., subset]
            flat = pts.reshape(-1, len(subset))
            center = flat.mean(0)
            W = np.linalg.inv(np.linalg.cholesky(np.cov(flat.T))).T
            dirs = rng.normal(size=(len(subset), 64))
            dirs /= np.linalg.norm(dirs, axis=0)
            proj = W @ dirs

            def projected(ch, center=center, proj=proj):
                return quantiles(
                    (block_sample(ch, rng, 2048) - center) @ proj, None, self.levels
                )

            qref = projected(pts)
            floors = [
                abs(projected(pts[:2]) - projected(pts[2:])).mean() for _ in range(6)
            ]
            self.metrics.append((subset, center, proj, qref, np.mean(floors)))

    def score(self, p, w=None):
        x = coordinates(p)
        scores = []
        for subset, center, proj, ref, floor in self.metrics:
            q = quantiles((x[:, subset] - center) @ proj, w, self.levels)
            scores.append(abs(q - ref).mean())
        med = quantiles(p, w, [0.5])[0]
        shifts = (med - self.interval[1]) / ((self.interval[2] - self.interval[0]) / 2)
        floor = self.metrics[0][-1]
        return {
            "sw": scores[0],
            "sw5": scores[1],
            "floor": floor,
            "floor5": self.metrics[1][-1],
            "rho_shift": shifts[0],
            "b_shift": shifts[1],
            "r_shift": shifts[2],
            "q2_shift": shifts[4],
            "sd_shift": shifts[8],
            "passed": bool(scores[0] <= floor + 0.2 and np.max(abs(shifts[:2])) <= 0.3),
        }
