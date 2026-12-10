"""Exact unsmoothed posterior-to-proposal ratios; diagnostic Pareto fit on raw tail."""

import sys

import numpy as np
import pandas as pd
import torch
from koi97_bench_neural import encode, make_model, precondition, sd_cdf
from koi97_expanded import orbit, physical_samples
from koi97_factorial import OLD, OUT, draws, experiment, item
from koi97_factorial_metrics import Reference
from koi97_prior_audit import valid
from koi97_ridge import CASES
from koi97_ridge import load as archived
from koi97_ridge_reference import qualified
from koi97_robust_evaluate import getchain
from scipy.special import logsumexp
from scipy.stats import genpareto


def phys_logdet(s, v):
    lr = orbit(s.row, v)[0]
    jac = np.log(np.log(10.0)) + lr * np.log(10.0) + v[:, 8]
    for col, key in ((5, "ECOSW"), (6, "ESINW")):
        jac += np.log(
            np.where(v[:, col] >= 0, abs(s.row[key + "_EUP"]), abs(s.row[key + "_ELO"]))
        )
    return jac


def supported(s, v):
    with np.errstate(invalid="ignore", divide="ignore"):
        lr, h, k, _ = orbit(s.row, v)
        lo, hi = s.raw.transit.density_bounds
        return (
            valid(s, v)
            & (v > s.raw.lo).all(1)
            & (v < s.raw.hi).all(1)
            & (lr > lo)
            & (lr < hi)
            & (np.hypot(h, k) < 1)
        )


@torch.no_grad()
def proposal_logp(s, net, obs, v, mode):
    cdf = obs["event"] if mode == "joint" else obs["cdf"]
    logq = np.full(len(v), np.nan)
    idx = np.flatnonzero(supported(s, v))
    if not len(idx):
        return logq
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        z, j = encode(
            s,
            obs["c"],
            precondition(obs["c"], obs["L"]),
            sd_cdf(cdf, True),
            v[idx],
            True,
            ridge=mode != "base",
        )
    ok = np.isfinite(z).all(1) & np.isfinite(j)
    if ok.any():
        dist = net(torch.tensor(obs["x"], dtype=torch.float32))
        lp = dist.log_prob(torch.tensor(z[ok], dtype=torch.float32)).double().numpy()
        logq[idx[ok]] = lp + j[ok]
    return logq


def exact_native(s, obs, v):
    lp = np.full(len(v), -np.inf)
    for i in np.flatnonzero(supported(s, v)):
        lp[i] = s.loglike(v[i], obs["y"]) - 0.5 * np.sum(
            (v[i, 5:7] / s.eclipse_scale) ** 2
        )
    return lp


def ratios(s, net, obs, v, mode, native=None):
    if native is None:
        native = exact_native(s, obs, v)
    q = proposal_logp(s, net, obs, v, mode)
    w = np.full(len(v), -np.inf)
    ok = np.isfinite(q) & np.isfinite(native)
    w[ok] = native[ok] - phys_logdet(s, v[ok]) - q[ok]
    return w, native, q


def weights(logw):
    if not np.isfinite(logw).any():
        raise ValueError("no usable importance draws")
    return np.exp(logw - logsumexp(logw))


def ess(w):
    return 1 / (w @ w)


def tail_index(logw):
    """MLE diagnostic only. Decline to fit when excesses cannot be represented."""
    a = np.sort(logw)
    m = min(len(a) // 5, int(3 * np.sqrt(len(a))))
    upper = a[-m:]
    u = a[-m - 1]
    if not np.isfinite(u) or upper[-1] - u > 680:
        return np.nan
    excess = np.expm1(upper - u)
    if np.unique(excess).size < 10:
        return np.nan
    return genpareto.fit(excess / np.max(excess), floc=0)[0]


def oldcase(name):
    s = experiment()
    i = CASES.index(name)
    obs = item(archived("cases"), i)
    rf = qualified(name)
    ref = None
    if rf:
        ch = getchain(rf)
        ref = Reference(s, ch)
        rr = np.random.default_rng(92711 + i)
        # Equal counts per independent reference chain.
        vr = np.concatenate([c[rr.choice(len(c), 128, replace=False)] for c in ch])
        target = exact_native(s, obs, vr)
    rows = []
    for arch in ("MDN", "NSF"):
        for mode in ("base", "joint"):
            net = make_model(arch, 1)
            net.load_state_dict(
                torch.load(OLD / f"R1_{arch}_1_train1_{mode}.pt", weights_only=True)
            )
            net.eval()
            v = np.concatenate(
                [draws(s, net, obs, 1024, 190265 + i + 831 * b, mode) for b in (0, 1)]
            )
            lw, native, q = ratios(s, net, obs, v, mode)
            w = weights(lw)
            k = tail_index(lw)
            halves = np.stack([weights(lw[:1024]), weights(lw[1024:])])
            numerical = int((~np.isfinite(q)).sum())
            stable = (
                ess(w) >= 100
                and min(map(ess, halves)) >= 30
                and halves.max() <= 0.1
                and k < 0.7
                and numerical == 0
            )
            row = {
                "case": name,
                "arch": arch,
                "mode": mode,
                "n": len(v),
                "unresolved": numerical,
                "ess": ess(w),
                "ess_half1": ess(halves[0]),
                "ess_half2": ess(halves[1]),
                "max_weight": w.max(),
                "top1pct": np.sort(w)[-int(np.ceil(0.01 * len(w))) :].sum(),
                "k": k,
                "stable": stable,
                "logZ_half_difference": abs(
                    logsumexp(lw[:1024]) - logsumexp(lw[1024:])
                ),
            }
            saved = {
                "v": v,
                "native": native,
                "logq_physical": q,
                "logweight": lw,
                "weight": w,
            }
            label = "inconclusive"
            if ref is not None:
                ref_lw, _, _ = ratios(s, net, obs, vr, mode, target)
                saved.update(reference_v=vr, reference_ratio=ref_lw)
                p = physical_samples(s.row, v)
                for prefix, score in (
                    ("raw", ref.score(p)),
                    ("weighted", ref.score(p, w)),
                    ("half1", ref.score(p[:1024], halves[0])),
                    ("half2", ref.score(p[1024:], halves[1])),
                ):
                    row.update({prefix + "_" + key: val for key, val in score.items()})
                ncore = int(np.sum(native >= np.median(target)))
                row.update(
                    core_hits=ncore, ref_above_ratio_max=np.mean(ref_lw > np.max(lw))
                )
                if (
                    stable
                    and row["half1_passed"]
                    and row["half2_passed"]
                    and row["weighted_passed"]
                ):
                    label = (
                        "covered; allocation corrected"
                        if not row["raw_passed"]
                        else "already matched"
                    )
                elif ncore == 0 or row["ref_above_ratio_max"] > 0.20:
                    label = "finite proposal undercoverage"
            row["diagnosis"] = label
            np.savez_compressed(OUT / f"weights_{name}_{arch}_{mode}.npz", **saved)
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / f"importance_{name}.csv", index=False)


if __name__ == "__main__":
    oldcase(sys.argv[1])
