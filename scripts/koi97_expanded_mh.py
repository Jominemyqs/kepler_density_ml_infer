"""Independent Metropolis cross-check with a frozen neural proposal and exact summary target."""

import argparse
from time import perf_counter

import numpy as np
import torch
from koi97_ablate import diagnostics
from koi97_expanded import OUT, SD_GRID, Experiment, orbit, save_json
from koi97_expanded_flow import (
    Posterior,
    bounded_shape,
    context,
    depth_factor,
    flux_features,
    precondition,
    sd_cdf,
    to_shape,
)
from scipy.special import ndtri
from scipy.stats import norm


@torch.no_grad()
def logproposal(post, embedding, v, observation=None):
    center, L, c, cdf = embedding
    event = post.key == "Bevent"
    cdf = sd_cdf(cdf, event)
    G = precondition(center, L)
    if post.depth_scale:
        G = depth_factor(G, np.exp(v[:, 8]))
    radius = v[:, 2]
    vector = v[:, [0, 1, 2, 3, 4, 7]].copy()
    vector[:, 5] += orbit(post.s.row, v)[3]
    if post.bounded:
        w, local_jac = bounded_shape(post.s.row, center, G, v[:, 5:7], to_shape(vector))
    else:
        w = np.linalg.solve(G, (to_shape(vector) - to_shape(center))[..., None])[..., 0]
        local_jac = -np.log(np.diagonal(G, axis1=-2, axis2=-1)).sum(-1)
    z = np.c_[3 * np.arcsinh(w / 3), v[:, 5:7]]
    logjac = (
        np.log(v[:, 1] / (radius * np.sqrt(v[:, 3])))
        + local_jac
        - 0.5 * np.log1p((w / 3) ** 2).sum(1)
    )
    if post.key[0] == "B":
        prob = np.interp(v[:, 8], SD_GRID, cdf)
        zsd = ndtri(np.clip(prob, 1e-15, 1 - 1e-15))
        local = np.clip(np.searchsorted(SD_GRID, v[:, 8]) - 1, 0, len(cdf) - 2)
        logjac += np.log(np.diff(cdf)[local] / np.diff(SD_GRID)[local]) - norm.logpdf(
            zsd
        )
        z = np.c_[z, zsd]
    features = context(c, cdf, event)
    if post.model.base_inputs:
        features = np.r_[features, flux_features(post.s, center, observation, event)]
    dist = post.model(torch.tensor(features, dtype=torch.float32))
    latent, ladj = dist.transform.call_and_ladj(torch.tensor(z, dtype=torch.float32))
    base = (
        dist.base
        if post.latent is None
        else torch.distributions.MultivariateNormal(
            post.latent["mean"], scale_tril=post.latent["L"]
        )
    )
    return (base.log_prob(latent) + ladj).numpy() + logjac


def run(s, which, key, n, label="expanded"):
    st = perf_counter()
    y = (
        s.real
        if which == "real"
        else np.load(OUT / "test.npz")["y"][int(which), int(key[0] == "B")]
    )
    embed = s.embed(y)
    post = Posterior(s, key, label)
    name = "mh_" + which + "_" + key
    if label != "expanded":
        name = label + "_" + name
    seed = 55000 + sum(map(ord, name))
    rng = np.random.default_rng(seed)
    draws = post.sample(embed, 4 * (n + 1), seed, y)[0]
    logq = logproposal(post, embed, draws, y)
    lp = np.array(
        [
            s.loglike(v, y, key == "Bevent") - 0.5 * (v[5] ** 2 + v[6] ** 2)
            for v in draws
        ]
    )
    ratios = (lp - logq).reshape(4, n + 1)
    draws = draws.reshape(4, n + 1, 9)
    chains = []
    accept = []
    for proposals, r in zip(draws, ratios):
        idx = 0
        indices = []
        for i in range(1, n + 1):
            if np.log(rng.random()) < r[i] - r[idx]:
                idx = i
            indices.append(idx)
        accept.append(len(set(indices)) / n)
        chains.append(proposals[indices[n // 6 :]])
    chains = np.array(chains)
    rho = 10 ** orbit(s.row, chains)[0]
    chain = np.concatenate(
        [chains[:, :, : 8 if key[0] == "A" else 9], rho[:, :, None]], axis=2
    )
    rh, ess = diagnostics(chain)
    np.savez_compressed(
        OUT / (name + "_chain.npz"),
        chain=chain,
        columns=s.raw.names[: chain.shape[-1] - 1] + ["rho_kg_m3"],
    )
    save_json(
        OUT / (name + ".json"),
        {
            "rhat": rh,
            "ess": ess,
            "accept": accept,
            "seconds": perf_counter() - st,
            "seed": seed,
            "nsteps": n,
        },
    )
    print(name, max(rh), min(ess), accept, flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("obs")
    a.add_argument("models", nargs="+")
    a.add_argument("--steps", type=int, default=1400)
    a.add_argument("--label", default="expanded")
    args = a.parse_args()
    s = Experiment()
    for key in args.models:
        run(s, args.obs, key, args.steps, args.label)
