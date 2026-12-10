"""Optimize the ablations, sample targeted posteriors and cross-validate by quarter."""

import argparse
import time

import emcee
import numpy as np
import pandas as pd
from koi97_events import DEST, Events, binned, write_json
from koi97_models import BASE, Fold, Individual, event_design, physical, sing
from scipy.special import logsumexp
from scipy.stats import multivariate_t, norm, rankdata

MODELS = {
    "A0": ("A0", "fold"),
    "A1": ("A1", "fold"),
    "A2": ("A2", "individual"),
    "B1": ("B1", "fold"),
    "B2": ("B2", "fold"),
    "C1": ("C1", "fold"),
    "D1": ("A0", "individual"),
    "D2": ("A0", "profile"),
    "E1": ("A0", "scale"),
    "B1_scale": ("B1", "scale"),
    "combined": ("combined", "fold"),
    "combined_profile": ("combined", "profile"),
    "combined_timed": ("combined_timed", "fold"),
}


def diagnostics(chain):
    """Independent chains. Split rank-normalized Rhat and integrated-time ESS."""
    n = len(chain[0]) // 2
    split = np.concatenate([chain[:, :n], chain[:, -n:]], axis=0)

    def rhat(a):
        within = np.mean(a.var(axis=1, ddof=1), axis=0)
        return np.sqrt((n - 1) / n + a.mean(axis=1).var(axis=0, ddof=1) / within)

    def normal(a):
        ranks = rankdata(a.reshape(-1, a.shape[-1]), axis=0).reshape(a.shape)
        return norm.ppf((ranks - 0.375) / (a.shape[0] * n + 0.25))

    z = normal(split)
    rh = np.maximum(rhat(z), rhat(normal(abs(split - np.median(split, axis=(0, 1))))))
    tau = emcee.autocorr.integrated_time(chain.transpose(1, 0, 2), quiet=True, tol=0)
    return rh, chain.shape[0] * chain.shape[1] / np.maximum(1, tau)


def local_cov(model, x):
    steps = {
        "logrho_app": 1e-5,
        "b": 1e-5,
        "ror": 1e-6,
        "offset_sec": 0.1,
        "period_sec": 0.001,
        "z_h": 0.003,
        "z_k": 0.003,
    }
    J = []
    for i, k in enumerate(model.names):
        d = np.zeros_like(x)
        d[i] = steps.get(k, 1e-5)
        J.append((model.residual(x + d) - model.residual(x - d)) / (2 * d[i]))
    J = np.array(J)
    return np.linalg.inv(J @ J.T)


class Proposal:
    """Scale coordinates before scipy's relative eigenvalue cutoff is applied."""

    def __init__(self, center, cov, df):
        self.center = center
        self.units = np.sqrt(np.diag(cov))
        correlation = cov / np.outer(self.units, self.units)
        self.dist = multivariate_t(np.zeros(len(center)), correlation, df=df)

    def rvs(self, n, random_state):
        return self.center + self.units * self.dist.rvs(n, random_state=random_state)

    def logpdf(self, v):
        return (
            self.dist.logpdf((v - self.center) / self.units) - np.log(self.units).sum()
        )


def posterior(model, fit, label, seed, n, proposal_cov=None, output_dir=DEST):
    """Independent Metropolis chains with fixed heavy-tailed proposal.

    An independent importance pilot adapts the proposal; pilot samples are discarded.
    Final proposal densities include both mixture components exactly.
    """
    rng = np.random.default_rng(seed)
    x = fit.x
    scale = MODELS.get(label, (None, None))[1] == "scale"
    cov = (local_cov(model, x) if proposal_cov is None else proposal_cov) * (
        np.sum(fit.fun**2) / len(fit.fun) if scale else 1.0
    )

    def lp(v):
        if np.any(v <= model.lo) or np.any(v >= model.hi):
            return -np.inf
        try:
            if hasattr(model, "logposterior"):
                return model.logposterior(v)
            z = model.data_res(v)
        except ValueError:
            return -np.inf
        chi = z @ z
        prior = sum(v[i] ** 2 for i, k in enumerate(model.names) if k.startswith("z_"))
        return -0.5 * (len(z) * np.log(chi / len(z)) if scale else chi) - 0.5 * prior

    proposal = Proposal(x, cov, df=6)
    pilot = proposal.rvs(1200, random_state=rng)
    weights = np.array([lp(p) for p in pilot]) - proposal.logpdf(pilot)
    weights = np.exp(weights - logsumexp(weights))
    center = weights @ pilot
    dev = pilot - center
    cov2 = (dev.T * weights) @ dev + 0.02 * cov
    adapted = Proposal(center, cov2, df=9)
    draws = adapted.rvs((4 * n), random_state=rng)
    broad = rng.random(len(draws)) < 0.2
    draws[broad] = proposal.rvs(broad.sum(), random_state=rng)

    def logq(v):
        return np.logaddexp(
            np.log(0.2) + proposal.logpdf(v), np.log(0.8) + adapted.logpdf(v)
        )

    target = np.array([lp(v) for v in draws])
    ratio = (target - logq(draws)).reshape(4, n)
    draws = draws.reshape(4, n, -1)
    chains = np.empty_like(draws)
    accepts = []
    for j in range(4):
        # Start from diverse finite pilot draws. Fixed kernel throughout production.
        state = pilot[rng.choice(len(pilot), p=weights)]
        current = lp(state) - logq(state)
        accepted = 0
        for i in range(n):
            if np.log(rng.random()) < ratio[j, i] - current:
                state = draws[j, i]
                current = ratio[j, i]
                accepted += 1
            chains[j, i] = state
        accepts.append(accepted / n)
    chains = chains[:, n // 6 :]
    flat = chains.reshape(-1, len(x))
    rho = np.array([10 ** physical(model.obs.row, model.names, p)[0] for p in flat])
    physical_chain = np.column_stack([flat, rho]).reshape(*chains.shape[:2], -1)
    rh, ess = diagnostics(physical_chain)
    qs = [0.025, 0.16, 0.5, 0.84, 0.975]
    info = {
        "quantile_order": qs,
        "quantiles": np.quantile(physical_chain.reshape(-1, len(x) + 1), qs, axis=0).T,
        "columns": model.names + ["rho_kg_m3"],
        "rhat": rh,
        "ess": ess,
        "accept": accepts,
        "correlation": np.corrcoef(physical_chain.reshape(-1, len(x) + 1).T),
        "rho_chain_medians": np.median(physical_chain[:, :, -1], axis=1),
    }
    extras = {}
    if scale:
        # Exact conditional posterior of s² under p(s) proportional to 1/s.
        residual_ss = np.array(
            [model.data_res(p) @ model.data_res(p) for p in flat[::10]]
        )
        extras["scale_draws"] = np.sqrt(
            residual_ss / rng.chisquare(len(model.y), len(residual_ss))
        )
        info["scale_quantiles"] = np.quantile(extras["scale_draws"], qs)
    np.savez_compressed(
        output_dir / (label + "_chain.npz"),
        chain=physical_chain,
        columns=info["columns"],
        **extras,
    )
    return info


def run(label, n):
    obs = Events()
    mode, rep = MODELS[label]
    model = (
        Individual(obs, mode, rep == "profile")
        if rep in ("individual", "profile")
        else Fold(obs, mode)
    )
    begin = time.perf_counter()
    fit = model.fit()
    if label == "B2":
        other = [
            model.fit([*fit.x[:3], h, r, a])
            for h, r, a in [(0.15, 0.3, 0.55), (0.6, 0.4, 0.7), (0.3, 0.95, 0.6)]
        ]
        fit = min([fit] + other, key=lambda f: f.cost)
    elapsed = time.perf_counter() - begin
    z = model.data_res(fit.x)
    if isinstance(model, Individual):
        phase_res, _, _ = binned(model.t, z * model.s, model.s, obs.edges)
    else:
        phase_res = z * model.s
    rho, h, k, u = physical(obs.row, model.names, fit.x)
    info = {
        "model": label,
        "representation": rep,
        "n": len(z),
        "names": model.names,
        "best": fit.x,
        "best_rho": 10**rho,
        "h": h,
        "k": k,
        "ld": u,
        "data_chi2": z @ z,
        "nuisance_coefficients": sum(obs.orders.values()) + len(obs.orders)
        if rep == "profile"
        else 0,
        "rms_ppm": np.sqrt(np.mean((z * model.s) ** 2)) * 1e6,
        "peak_phase_ppm": max(abs(phase_res)) * 1e6,
        "feature_ppm": phase_res[47] * 1e6,
        "phase_res_ppm": phase_res * 1e6,
        "fit_seconds": elapsed,
    }
    if label == "B2":
        finer = Fold(obs, mode, fac=0.006)
        info["integration_difference_ppm"] = (
            np.max(abs(finer.predict(fit.x) - model.predict(fit.x))) * 1e6
        )
    if label == "B2":
        # Constant-volume cone map. The same probability measure in c-space
        # makes the weakly constrained intensity direction nearly linear.
        model.names = BASE + ["c2", "c3", "c4"]
        fit.x = np.r_[fit.x[:3], sing(*fit.x[3:])]
        model.lo[3:] = [-20, -30, -20]
        model.hi[3:] = [20, 20, 20]
    begin = time.perf_counter()
    post = posterior(model, fit, label, 9701 + list(MODELS).index(label), n)
    info.update(post, sample_seconds=time.perf_counter() - begin)
    write_json(label + ".json", info)
    print(
        label,
        info["data_chi2"],
        info["quantiles"][-1],
        max(info["rhat"]),
        min(info["ess"]),
        flush=True,
    )


def cross_validate():
    obs = Events()
    quarters = np.array([obs.quarter(e) for e in obs.epochs])
    out = []
    for q in np.unique(quarters):
        train = event_design(obs, obs.epochs[quarters != q])
        test = event_design(obs, obs.epochs[quarters == q])
        for mode in ["A0", "A1", "B1", "B2", "combined"]:
            m = Fold(obs, mode, train)
            fit = m.fit()
            held = Fold(obs, mode, test)
            z = held.data_res(fit.x)
            out.append(
                {
                    "quarter": q,
                    "model": mode,
                    "test_chi2": z @ z,
                    "feature_ppm": z[47] * held.s[47] * 1e6,
                    "train_rho": 10 ** physical(obs.row, m.names, fit.x)[0],
                }
            )
    pd.DataFrame(out).to_csv(DEST / "heldout_quarters.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", default=list(MODELS))
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--cross-validate", action="store_true")
    args = parser.parse_args()
    for label in args.models:
        run(label, args.steps)
    if args.cross_validate:
        cross_validate()
