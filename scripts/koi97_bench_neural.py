"""Matched MLP–MDN and spline flow in common, support-aware, physical coordinates."""

import argparse
from copy import deepcopy
from time import perf_counter
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical, MixtureSameFamily, MultivariateNormal
from scipy.special import ndtri, ndtr
from koi97_expanded import orbit, SD_GRID, save_json
from koi97_expanded_flow import (
    Estimator,
    bounded_shape,
    context,
    depth_factor,
    flux_features,
    precondition,
    sd_cdf,
    to_shape,
)
from koi97_projection import Projection, OUT
from model import scaled_axis
from koi97_orbit_bounds import apparent_limits, orbital_encode, orbital_decode

TRAIN = ["pilot", *[f"train{i}" for i in range(1, 7)]]
NORMAL_CONST = 0.5 * np.log(2 * np.pi)


class GaussianMixture(nn.Module):
    def __init__(self, dim, inputs, count, width):
        super().__init__()
        self.dim, self.count = dim, count
        self.net = nn.Sequential(
            nn.Linear(inputs, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, count * (1 + dim + dim * (dim + 1) // 2)),
        )
        self.register_buffer("ij", torch.tril_indices(dim, dim))
        nn.init.normal_(self.net[-1].weight, std=0.005)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        d = self.dim
        head = self.net(x).unflatten(-1, (self.count, -1))
        logits, mu, lower = head[..., 0], head[..., 1 : d + 1], head[..., d + 1 :]
        L = lower.new_zeros((*lower.shape[:-1], d, d))
        i, j = self.ij
        L[..., i, j] = torch.where(i == j, nn.functional.softplus(lower) + 0.06, lower)
        return MixtureSameFamily(
            Categorical(logits=logits), MultivariateNormal(mu, scale_tril=L)
        )


def make_model(arch, variant, inputs=224):
    width = (48, 64)[variant]
    m = Estimator(9, inputs, 45, width=width)
    if arch == "MDN":
        m.flow = GaussianMixture(9, 53, (2, 4)[variant], width)
    return m


def features(s, y, emb):
    c, L, ctx, cdf = emb
    return np.r_[context(ctx, sd_cdf(cdf, True), True), flux_features(s, c, y, True)]


def physical_box(s):
    return (
        s.raw.transit.density_bounds,
        (s.raw.lo[1], s.raw.hi[1]),
        (s.raw.lo[2], s.raw.hi[2]),
    )


def encode(s, c, G, cdf, v, shape_first=False, ridge=False):
    """Return latent z and ln |dz/dphysical|; G is the preconditioned fit factor."""
    n = len(v)
    cdf = np.broadcast_to(cdf, (n, len(SD_GRID)))
    lsd = v[:, 8]
    ind = np.searchsorted(SD_GRID, lsd).clip(1, len(SD_GRID) - 1) - 1
    step = SD_GRID[1] - SD_GRID[0]
    slope = (cdf[np.arange(n), ind + 1] - cdf[np.arange(n), ind]) / step
    p = cdf[np.arange(n), ind] + (lsd - SD_GRID[ind]) * slope
    zsd = ndtri(p)
    coord = v[:, [0, 1, 2, 3, 4, 7]].copy()
    lr, h, k, dt = orbit(s.row, v)
    coord[:, -1] += dt
    zhk = v[:, 5:7]
    w, j = bounded_shape(
        s.row,
        c,
        depth_factor(G, np.exp(lsd)),
        zhk,
        to_shape(coord),
        physical_box=physical_box(s),
        ridge=ridge,
        apparent_bounds=(s.raw.lo[0], s.raw.hi[0]),
        shape_first_bounds=apparent_limits(s, zhk[:, 0]) if shape_first else None,
    )
    z = np.c_[3 * np.arcsinh(w / 3), 12 * np.arctanh(zhk / 12), zsd]
    j += np.log(v[:, 1] / (v[:, 2] * np.sqrt(v[:, 3]))) - 0.5 * np.log1p(
        (w / 3) ** 2
    ).sum(1)
    j += (
        -np.log1p(-((zhk / 12) ** 2)).sum(1) + np.log(slope) + zsd**2 / 2 + NORMAL_CONST
    )
    if shape_first:
        z[:, 7], orbital_jac = orbital_encode(s, v[:, 0], zhk[:, 0], zhk[:, 1])
        j += orbital_jac + np.log1p(-((zhk[:, 1] / 12) ** 2))
    j -= np.log(10**lr * np.log(10)) + lsd
    for zcol, key in zip(zhk.T, ("ECOSW", "ESINW")):
        j -= np.log(
            np.where(zcol >= 0, abs(s.row[key + "_EUP"]), abs(s.row[key + "_ELO"]))
        )
    return z, j


def decode(s, emb, z, shape_first=False, ridge=False):
    c, L, _, cdf = emb
    hk = 12 * np.tanh(z[:, 6:8] / 12)
    lsd = np.interp(ndtr(z[:, 8]), sd_cdf(cdf, True), SD_GRID)
    factor = depth_factor(precondition(c, L), np.exp(lsd))
    limits = apparent_limits(s, hk[:, 0]) if shape_first else None
    if shape_first:
        first, _ = bounded_shape(
            s.row,
            c,
            factor,
            hk,
            3 * np.sinh(z[:, :6] / 3),
            inverse=True,
            physical_box=physical_box(s),
            ridge=ridge,
            shape_first_bounds=limits,
        )
        apparent = first[:, 1] + 1.5 * np.log10(1 - first[:, 0])
        hk[:, 1] = orbital_decode(s, apparent, hk[:, 0], z[:, 7])
    a, _ = bounded_shape(
        s.row,
        c,
        factor,
        hk,
        3 * np.sinh(z[:, :6] / 3),
        inverse=True,
        physical_box=physical_box(s),
        ridge=ridge,
        shape_first_bounds=limits,
        apparent_bounds=(s.raw.lo[0], s.raw.hi[0]),
    )
    v = np.c_[
        a[:, 1] + 1.5 * np.log10(1 - a[:, 0]),
        np.sqrt(a[:, 0]),
        np.exp(a[:, 2]),
        a[:, 3] ** 2,
        a[:, 4],
        hk,
        a[:, 5],
        lsd,
    ]
    v[:, 7] -= orbit(s.row, v)[3]
    return v


def records(s, labels, shape_first=False):
    rep = int(s.rep == "R1")
    buf = []
    for label in labels:
        with np.load(OUT / (label + ".npz")) as d:
            v, y, c, L, ctx, cdf = [
                d[k] for k in ("v", "y", "center", "L", "ctx", "cdf")
            ]
        cdf = cdf[:, rep]
        z, j = encode(s, c, precondition(c, L), sd_cdf(cdf, True), v, shape_first)
        x = np.array(
            [features(s, f, emb) for f, emb in zip(y[:, rep], zip(c, L, ctx, cdf))]
        )
        buf.append((x, z, j))
    return [torch.tensor(np.concatenate(col), dtype=torch.float32) for col in zip(*buf)]


def fit(s, arch, variant, train, val, suffix="", seed=17291, output=OUT):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x, z, j = train
    model = make_model(arch, variant, inputs=x.shape[-1])
    vx, vz, vj = val
    model.mu.copy_(x.mean(0))
    model.sigma.copy_(x.std(0).clamp_min(0.01))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0003)
    history = []
    best = np.inf
    start = perf_counter()
    for epoch in range(65):
        total = 0.0
        for ids in np.array_split(rng.permutation(len(x)), int(np.ceil(len(x) / 128))):
            loss = -model(x[ids]).log_prob(z[ids]).mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 4.0)
            optimizer.step()
            total += float(loss.detach()) * len(ids)
        with torch.no_grad():
            nll = float(-(model(vx).log_prob(vz) + vj).mean())
        history.append([total / len(x) - float(j.mean()), nll])
        if nll < best - 0.002:
            best, win, state = nll, epoch, deepcopy(model.state_dict())
        elif epoch - win >= 9:
            break
    tag = f"{s.rep}_{arch}_{variant}{suffix}"
    torch.save(state, output / (tag + ".pt"))
    info = dict(
        arch=arch,
        rep=s.rep,
        variant=variant,
        n=len(x),
        seed=seed,
        best=best,
        epoch=win,
        params=sum(t.numel() for t in model.parameters()),
        history=history,
        seconds=perf_counter() - start,
    )
    save_json(output / (tag + ".json"), info)
    return info


class Neural:
    def __init__(self, s, arch):
        import json

        self.s = s
        info = json.loads((OUT / f"{s.rep}_{arch}.json").read_text())
        variant = info["variant"]
        self.model = make_model(arch, variant)
        self.model.load_state_dict(
            torch.load(OUT / f"{s.rep}_{arch}_{variant}.pt", weights_only=True)
        )
        self.model.eval()

    @torch.no_grad()
    def distribution(self, y, emb):
        return self.model(torch.tensor(features(self.s, y, emb), dtype=torch.float32))

    @torch.no_grad()
    def sample(self, y, emb, n, seed):
        torch.manual_seed(seed)
        v = decode(self.s, emb, self.distribution(y, emb).sample((n,)).double().numpy())
        rho, h, k, _ = orbit(self.s.row, v)
        if not (
            np.isfinite(v).all()
            and (v >= self.s.raw.lo - 1e-10).all()
            and (v <= self.s.raw.hi + 1e-10).all()
            and (rho >= 2.1 - 1e-10).all()
            and (rho <= 3.4 + 1e-10).all()
            and (np.hypot(h, k) < 1).all()
            and (
                scaled_axis(rho, self.s.row["NEA_PERIOD"]) * (1 - np.hypot(h, k))
                > 1 + v[:, 2]
            ).all()
        ):
            raise ValueError("posterior support failure")
        return v

    @torch.no_grad()
    def log_prob(self, y, emb, v):
        """Density w.r.t. physical rho,b,r,q1,q2,h,k,seconds,sd at internal rows v."""
        s = self.s
        v = np.atleast_2d(v)
        rho, *_ = orbit(s.row, v)
        mask = (v > s.raw.lo).all(1) & (v < s.raw.hi).all(1) & (rho > 2.1) & (rho < 3.4)
        out = np.full(len(v), -np.inf)
        if mask.any():
            z, j = encode(
                s, emb[0], precondition(*emb[:2]), sd_cdf(emb[3], True), v[mask]
            )
            out[mask] = (
                self.distribution(y, emb)
                .log_prob(torch.tensor(z, dtype=torch.float32))
                .numpy()
                + j
            )
        return out


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("rep", choices=["R0", "R1"])
    a.add_argument("--learning", action="store_true")
    args = a.parse_args()
    s = Projection(args.rep)
    start = perf_counter()
    train, val = records(s, TRAIN), records(s, ["validation"])
    prep = perf_counter() - start
    for arch in ("MDN", "NSF"):
        if args.learning:
            import json

            variant = json.loads((OUT / f"{s.rep}_{arch}.json").read_text())["variant"]
            for n in (1504, 3552):
                fit(s, arch, variant, [a[:n] for a in train], val, suffix=f"_n{n}")
            continue
        scores = [fit(s, arch, v, train, val) for v in (0, 1)]
        winner = min(scores, key=lambda x: x["best"])
        save_json(
            OUT / f"{s.rep}_{arch}.json",
            dict(
                **winner,
                prep_seconds=prep,
                tuning_seconds=sum(item["seconds"] for item in scores),
            ),
        )
        print(s.rep, arch, winner["variant"], winner["best"], flush=True)
