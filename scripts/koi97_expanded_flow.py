"""One conditional neural spline flow design for both expanded inference stages."""

import argparse
from time import perf_counter

import numpy as np
import torch
from koi97_expanded import (
    FIXED_SD,
    OUT,
    SD_GRID,
    Experiment,
    orbit,
    save_json,
)
from model import scaled_axis
from scipy.special import expit, logit, ndtr, ndtri
from torch import nn
from zuko.flows import NSF

torch.set_num_threads(1)


def to_shape(x):
    b = x[..., 1]
    return np.stack(
        [
            b * b,
            x[..., 0] - 1.5 * np.log10(1 - b * b),
            np.log(x[..., 2]),
            np.sqrt(x[..., 3]),
            x[..., 4],
            x[..., 5],
        ],
        axis=-1,
    )


def precondition(center, L):
    step = np.array([1e-5, 1e-5, 1e-7, 1e-6, 1e-6, 0.01])
    J = np.stack(
        [
            (to_shape(center + u) - to_shape(center - u)) / (2 * s)
            for u, s in zip(np.diag(step), step)
        ],
        axis=-1,
    )
    jac = J @ L
    return np.linalg.cholesky(jac @ jac.swapaxes(-1, -2) + 1e-17 * np.eye(6))


def sd_cdf(cdf, event):
    uniform = np.linspace(0, 1, len(SD_GRID))
    return 0.98 * cdf + 0.02 * uniform if event else np.broadcast_to(uniform, cdf.shape)


def context(c, cdf, event):
    if not event:
        return c
    # Likelihood-derived features of within-event central depth variations.
    return np.concatenate([c, cdf[..., ::12]], axis=-1)


def flux_features(s, center, y, event):
    # Asinh keeps all residuals, including outliers. Together with center, these
    # channels reconstruct the observing summary received by reference MCMC.
    f = y[: s.nb]
    folded = np.arcsinh((f - s.fast_curve(center)) / s.err)
    if not event:
        return folded
    event_channels = np.zeros(len(s.good))
    event_channels[s.good] = np.arcsinh((y[s.nb :] - f[s.central]) / s.cs)
    return np.r_[folded, event_channels]


def depth_factor(G, sd, n_events=98):
    # A random mean event depth changes log radius by approximately half the
    # relative depth change. This only preconditions the flow coordinates.
    cov = G @ G.swapaxes(-1, -2)
    sd = np.asarray(sd)
    cov = np.broadcast_to(
        cov, (*np.broadcast_shapes(cov.shape[:-2], sd.shape), 6, 6)
    ).copy()
    cov[..., 2, 2] += (0.5 * sd / np.sqrt(n_events)) ** 2
    return np.linalg.cholesky(cov)


def bounded_shape(
    row,
    center,
    G,
    zhk,
    values,
    inverse=False,
    apparent_bounds=None,
    shape_first_bounds=None,
    physical_box=((2.1, 3.4), (0.15, 0.85), (0.055, 0.12)),
    ridge=False,
):
    """Triangular smooth map of the local Fisher coordinates to the prior interior.

    The map is approximately identity many local standard errors from a boundary.
    h and k are known when transforming the duration and apparent mid-time.
    """
    n = len(zhk)
    base = np.broadcast_to(to_shape(center), (n, 6))
    G = np.broadcast_to(G, (n, 6, 6))
    original = np.zeros((n, 6))
    actual = np.zeros_like(original)
    transformed = np.zeros_like(original)
    v = np.zeros((n, 9))
    v[:, 5:7] = zhk
    logg3 = -orbit(row, v)[0]
    logdet = np.zeros(n)
    bounds_by_axis = [
        np.square(physical_box[1]),
        None,
        np.log(physical_box[2]),
        (0, 1),
        (0, 1),
        None,
    ]
    order = [4, 0, 1, 2, 3, 5] if ridge else range(6)
    if ridge:
        # Re-factor the same local shape covariance in the new conditional order.
        ordered = G[:, order, :]
        # QR avoids squaring the condition number for weakly constrained grazing fits.
        upper = np.linalg.qr(ordered.swapaxes(-1, -2), mode="r")
        G = (
            np.sign(np.diagonal(upper, axis1=-2, axis2=-1))[..., None] * upper
        ).swapaxes(-1, -2)
    for i, j in enumerate(order):
        bounds = bounds_by_axis[j]
        if j == 1:
            shift = logg3 - 1.5 * np.log10(1 - actual[:, 0])
            bounds = (physical_box[0][0] + shift, physical_box[0][1] + shift)
            if apparent_bounds is not None:
                off = shift - logg3
                bounds = (
                    np.maximum(bounds[0], apparent_bounds[0] + off),
                    np.minimum(bounds[1], apparent_bounds[1] + off),
                )
            if shape_first_bounds is not None:
                off = -1.5 * np.log10(1 - actual[:, 0])
                bounds = (shape_first_bounds[0] + off, shape_first_bounds[1] + off)
        if j == 5:
            v[:, 1] = np.sqrt(actual[:, 0])
            v[:, 0] = actual[:, 1] + 1.5 * np.log10(1 - actual[:, 0])
            dt = orbit(row, v)[3]
            bounds = (-300 + dt, 300 + dt)
        low, high = bounds
        loc = base[:, j] + (G[:, i, :i] * original[:, :i]).sum(1)
        clipped = np.clip(loc, low, high)
        scale = G[:, i, i]
        a = (low - clipped) / scale
        b = (high - clipped) / scale
        if ridge and j == 4:
            if inverse:
                actual[:, j] = expit(values[:, j])
            else:
                actual[:, j] = values[:, j]
                transformed[:, j] = logit(actual[:, j])
                logdet -= np.log(actual[:, j]) + np.log1p(-actual[:, j])
        elif inverse:
            y = values[:, j]
            w = np.logaddexp(a, y) - np.logaddexp(0.0, y - b)
            actual[:, j] = clipped + scale * w
        else:
            actual[:, j] = values[:, j]
            w = (actual[:, j] - clipped) / scale
            left = -np.expm1(a - w)
            right = -np.expm1(w - b)
            transformed[:, j] = w + np.log(left) - np.log(right)
            logdet += np.log(1 / left + 1 / right - 1) - np.log(scale)
        original[:, i] = (actual[:, j] - loc) / scale
    return (actual if inverse else transformed), logdet


def load_split(row, key, files, depth_scale=False, bounded=False, design=None):
    records = []
    j = int(key[0] == "B")
    event = key == "Bevent"
    for name in files:
        d = np.load(OUT / (name + ".npz"))
        v = d["v"]
        c = d["center"][:, j]
        coord = v[:, [0, 1, 2, 3, 4, 7]].copy()
        coord[:, -1] += orbit(row, v)[3]
        G = precondition(c, d["L"][:, j])
        if depth_scale:
            G = depth_factor(G, np.exp(v[:, -1]) if j else FIXED_SD)
        if bounded:
            z, _ = bounded_shape(row, c, G, v[:, 5:7], to_shape(coord))
        else:
            z = np.linalg.solve(G, (to_shape(coord) - to_shape(c))[..., None])[..., 0]
        z = np.c_[3 * np.arcsinh(z / 3), v[:, 5:7]]
        cdf = sd_cdf(d["cdf"][:, j], event)
        if j:
            z = np.c_[
                z,
                ndtri(
                    np.clip(
                        [np.interp(sd, SD_GRID, f) for sd, f in zip(v[:, -1], cdf)],
                        1e-8,
                        1 - 1e-8,
                    )
                ),
            ]
        conditioning = context(d["ctx"][:, j], cdf, event)
        if design is not None:
            residuals = np.array(
                [
                    flux_features(design, center, y, event)
                    for center, y in zip(c, d["y"][:, j])
                ]
            )
            conditioning = np.column_stack([conditioning, residuals])
        records.append((conditioning, z))
    return tuple(
        torch.tensor(np.concatenate(a), dtype=torch.float32) for a in zip(*records)
    )


class Estimator(nn.Module):
    def __init__(self, features, inputs, base_inputs=None, width=48):
        super().__init__()
        self.base_inputs = base_inputs
        if base_inputs:
            self.encoder = nn.Linear(inputs - base_inputs, 8)
            nn.init.zeros_(self.encoder.weight)
            nn.init.zeros_(self.encoder.bias)
        self.flow = NSF(
            features,
            context=(base_inputs + 8 if base_inputs else inputs),
            bins=6,
            transforms=3,
            hidden_features=(width, width),
        )
        self.register_buffer("mu", torch.zeros(inputs))
        self.register_buffer("sigma", torch.ones(inputs))

    def forward(self, x):
        x = (x - self.mu) / self.sigma
        if self.base_inputs:
            x = torch.cat(
                [
                    x[..., : self.base_inputs].clamp(-8, 8),
                    self.encoder(x[..., self.base_inputs :]).tanh(),
                ],
                dim=-1,
            )
        else:
            x = x.clamp(-8, 8)
        return self.flow(x)


def train(s, key, files, label):
    from copy import deepcopy

    seed = 8120
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    depth_scale = label != "pilot"
    bounded = label in ("final", "bounded_pilot", "matched")
    design = s if label == "matched" else None
    x, y = load_split(s.row, key, files, depth_scale, bounded, design)
    vx, vy = load_split(s.row, key, ["validation"], depth_scale, bounded, design)
    base_inputs = (45 if key == "Bevent" else 24) if design else None
    m = Estimator(y.shape[1], x.shape[1], base_inputs)
    m.mu.copy_(x.mean(0))
    m.sigma.copy_(x.std(0).clamp_min(0.01))
    opt = torch.optim.AdamW(m.parameters(), lr=0.001, weight_decay=0.0003)
    history = []
    best = np.inf
    start = perf_counter()
    for epoch in range(65):
        loss_sum = 0
        for block in np.array_split(
            rng.permutation(len(y)), int(np.ceil(len(y) / 128))
        ):
            loss = -m(x[block]).log_prob(y[block]).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 4)
            opt.step()
            loss_sum += float(loss.detach()) * len(block)
        with torch.no_grad():
            val = float(-m(vx).log_prob(vy).mean())
        history.append([loss_sum / len(y), val])
        if val < best - 0.002:
            best = val
            state = deepcopy(m.state_dict())
            win = epoch
        elif epoch - win >= 9:
            break
    name = label + "_" + key
    torch.save(
        {
            "state": state,
            "key": key,
            "base_inputs": base_inputs,
            "bounded": bounded,
            "depth_scale": depth_scale,
            "features": y.shape[1],
            "inputs": x.shape[1],
            "seed": seed,
        },
        OUT / (name + ".pt"),
    )
    save_json(
        OUT / (name + ".json"),
        {
            "seed": seed,
            "train_files": files,
            "n": len(x),
            "history": history,
            "best_epoch": win,
            "validation_nll": best,
            "seconds": perf_counter() - start,
        },
    )
    print(name, len(x), best, epoch, perf_counter() - start, flush=True)


class Posterior:
    def __init__(self, s, key, label="calibrated"):
        self.s = s
        self.key = key
        ck = torch.load(OUT / (label + "_" + key + ".pt"), weights_only=True)
        self.model = Estimator(ck["features"], ck["inputs"], ck.get("base_inputs"))
        self.model.load_state_dict(ck["state"])
        self.model.eval()
        self.latent = ck.get("latent")
        self.bounded = ck.get("bounded", False)
        self.depth_scale = ck.get("depth_scale", False)

    @torch.no_grad()
    def sample(self, embedding, n, seed, observation=None):
        torch.manual_seed(seed)
        center, L, c, cdf = embedding
        event = self.key == "Bevent"
        cdf = sd_cdf(cdf, event)
        features = context(c, cdf, event)
        if self.model.base_inputs:
            features = np.r_[
                features, flux_features(self.s, center, observation, event)
            ]
        x = torch.tensor(features, dtype=torch.float32)
        dist = self.model(x)
        G = precondition(center, L)
        samples = []
        kept = 0
        total = 0
        valid_count = 0
        for _ in range(24):
            batch = max(96, int((n - kept) * 1.15))
            if self.latent is None:
                simulated = dist.sample((batch,))
            else:
                base = (
                    dist.base.sample((batch,)) @ self.latent["L"].T
                    + self.latent["mean"]
                )
                simulated = dist.transform.inv(base)
            z = simulated.numpy().astype(float)
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                sdlog = (
                    np.interp(ndtr(z[:, 8]), cdf, SD_GRID)
                    if self.key[0] == "B"
                    else np.full(batch, np.log(FIXED_SD))
                )
                factor = (
                    depth_factor(G, np.exp(sdlog), sum(self.s.good))
                    if self.depth_scale
                    else G
                )
                unscaled = 3 * np.sinh(z[:, :6] / 3)
                if self.bounded:
                    shape, _ = bounded_shape(
                        self.s.row, center, factor, z[:, 6:8], unscaled, inverse=True
                    )
                else:
                    shape = to_shape(center) + (factor @ unscaled[..., None])[..., 0]
                b = np.sqrt(shape[:, 0])
                v = np.column_stack(
                    [
                        shape[:, 1] + 1.5 * np.log10(1 - b * b),
                        b,
                        np.exp(shape[:, 2]),
                        shape[:, 3] ** 2,
                        shape[:, 4],
                        z[:, 6:8],
                        shape[:, 5],
                        sdlog,
                    ]
                )
                rho, h, k, dt = orbit(self.s.row, v)
                v[:, 7] -= dt
                ok = (
                    (shape[:, 3] > 0)
                    & (rho >= 2.1)
                    & (rho <= 3.4)
                    & (v > self.s.raw.lo).all(1)
                    & (v < self.s.raw.hi).all(1)
                )
                ok &= (
                    scaled_axis(rho, self.s.row["NEA_PERIOD"]) * (1 - np.hypot(h, k))
                    > 1 + v[:, 2]
                )
            total += batch
            valid_count += ok.sum()
            samples.append(v[ok])
            kept += ok.sum()
            if kept >= n:
                break
        if kept < n:
            raise ValueError("insufficient posterior support acceptance")
        return np.concatenate(samples)[:n], valid_count / total


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("label")
    a.add_argument("files", nargs="+")
    args = a.parse_args()
    s = Experiment()
    for k in ("Afold", "Bfold", "Bevent"):
        train(s, k, args.files, args.label)
