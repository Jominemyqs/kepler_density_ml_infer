"""Observation-only branch proposals using frozen KOI-97 networks and exact R1 weights."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from koi97_bench_neural import features
from koi97_expanded import orbit, physical_samples
from koi97_factorial import (
    GROUPS,
    block,
    checkpoint,
    draws,
    experiment,
    item,
    model,
    stack,
)
from koi97_factorial import (
    OUT as PREVIOUS,
)
from koi97_factorial_importance import (
    ess,
    exact_native,
    phys_logdet,
    proposal_logp,
    supported,
    tail_index,
    weights,
)
from koi97_factorial_metrics import Reference
from koi97_factorial_reference import qualified, reference
from koi97_ridge import event_cdf
from koi97_robust_evaluate import getchain
from scipy.optimize import least_squares
from scipy.special import logsumexp

OUT = PREVIOUS.parent / "koi97_branch_proposal"
OUT.mkdir(exist_ok=True)
BLOCKS = (20, 21)
CASES = tuple(f"{g}{i}" for i in BLOCKS for g in GROUPS)
ARCHS = ("MDN", "NSF")
METHODS = ("legacy", "winner", "mixture")
# Equal draw budget for every proposal, including the legacy comparison.
HALF = 1024
STARTS = (0.52, 0.15, 0.95)


def side_fit(s, y, c, grazing):
    """Use a fraction of the feasible b interval. Return local preconditioner in physical fit coordinates."""
    rlo, rhi = s.raw.lo[2], s.raw.hi[2]
    blo, bhi = s.raw.lo[1], s.raw.hi[1]

    # Both branches are nonempty throughout P2's radius domain.
    def impact(r):
        return (1 - r, bhi) if grazing else (blo, 1 - r)

    def physical(z):
        x = z.copy()
        a, b = impact(z[2])
        x[1] = a + z[1] * (b - a)
        return x

    def fun(z):
        return (s.fast_curve(physical(z)) - y[: s.nb]) / s.err

    lo = np.array([s.fit_box[0][0], 1e-6, rlo + 1e-8, 0.0001, 0.0001, -900.0])
    hi = np.array([s.fit_box[1][0], 1 - 1e-6, rhi - 1e-8, 0.999999, 0.999999, 900.0])
    init = np.clip(c, lo + 1e-7, hi - 1e-7)
    a, b = impact(init[2])
    init[1] = np.clip((c[1] - a) / (b - a), 0.1, 0.9)
    fit = least_squares(
        fun,
        init,
        bounds=(lo, hi),
        x_scale=[0.3, 0.30, 0.02, 0.3, 0.3, 100],
        max_nfev=150,
        ftol=1e-7,
    )
    x = physical(fit.x)
    a, b = impact(x[2])
    # dx/dz changes two entries of the b row; undo it before reusing the Fisher preconditioner.
    deriv = np.eye(6)
    deriv[1, 1] = b - a
    deriv[1, 2] = fit.x[1] - 1 if grazing else -fit.x[1]
    jac = np.linalg.solve(deriv.T, fit.jac.T).T
    return s.embedding_at_fit(y, x, jac, fit.fun), 2 * fit.cost


def anchor_score(s, y, emb):
    """Maximum of a *discrete proxy scan* of exact R1 evaluations. Used only for proposal allocation."""
    c = emb[0]
    sd = np.interp(0.5, event_cdf(s, y, c), np.linspace(-8, -2, 241))
    grid = []
    for k in (-3.0, -1.0, 0.0, 1.0, 3.0):
        v = np.array([*c[:5], 0.0, k, c[5], sd])
        v[7] -= orbit(s.row, v)[3]
        grid.append(v)
    values = exact_native(s, {"y": y}, np.array(grid))
    return float(values.max())


def charts(s, y):
    original = [s.embed(y, b, True) for b in STARTS]
    old = min(original, key=lambda pair: pair[1])
    tight = min(
        (s.embed(y, b, True, fit_limb_upper=(1.0, 1.0)) for b in STARTS),
        key=lambda pair: pair[1],
    )
    restart = s.embed(y, return_score=True, fit_start=tight[0][0])
    candidates = [("legacy", old), ("bounded", tight), ("restart", restart)]
    for grazing in (False, True):
        candidates.append(
            ("side_G" if grazing else "side_N", side_fit(s, y, tight[0][0], grazing))
        )
    records = []
    contexts = []
    for label, (emb, cost) in candidates:
        c, L, _, cdf = emb
        score = anchor_score(s, y, emb)
        contexts.append(
            {
                "y": y,
                "c": c,
                "L": L,
                "cdf": cdf,
                "event": event_cdf(s, y, c),
                "x": features(s, y, emb),
            }
        )
        records.append(
            {
                "anchor": label,
                "chi2": cost,
                "target_proxy": score,
                "b": c[1],
                "r": c[2],
                "q1": c[3],
                "q2": c[4],
                "grazing": bool(c[1] + c[2] > 1),
            }
        )
    viable = [i for i, r in enumerate(records) if np.isfinite(r["target_proxy"])]
    if not viable:
        return (
            contexts,
            records,
            {"legacy": {0: 1.0}, "winner": {0: 1.0}, "mixture": {0: 1.0}},
        )
    best = max(viable, key=lambda i: records[i]["target_proxy"])
    retained = []
    for grazing in (False, True):
        side = [i for i in viable if records[i]["grazing"] == grazing]
        if side:
            j = max(side, key=lambda i: records[i]["target_proxy"])
            if records[j]["target_proxy"] >= records[best]["target_proxy"] - 12.5:
                retained.append(j)
    mixture = {j: 0.875 / len(retained) for j in retained}
    mixture[0] = mixture.get(0, 0.0) + 0.125
    return (
        contexts,
        records,
        {"legacy": {0: 1.0}, "winner": {best: 1.0}, "mixture": mixture},
    )


def getobs(name):
    path = PREVIOUS if name == "GI01" else OUT
    with np.load(path / f"block{name[2:]}.npz") as d:
        return item(d, list(d["case"]).index(name))


def draw_mixture(s, net, contexts, allocation, seed):
    """Stratified mixture per half; exact integer counts so the balance denominator matches."""
    vs = []
    ids = []
    for stage in (0, 1):
        for idx, p in sorted(allocation.items()):
            n = int(p * HALF)
            if n != p * HALF:
                raise ValueError("fractional mixture allocation")
            vs.append(draws(s, net, contexts[idx], n, seed + 1009 * stage + 59 * idx))
            ids.extend([idx] * n)
    v = np.concatenate(vs)
    components = np.stack(
        [
            np.log(p) + proposal_logp(s, net, contexts[i], v, "joint")
            for i, p in sorted(allocation.items())
        ]
    )
    logq = logsumexp(components, axis=0)
    try:
        target = exact_native(s, contexts[0], v)
    except ValueError as exc:
        if str(exc) != "physical log density outside prior":
            raise
        # The scalar transit evaluator and vector support test can round differently
        # at an endpoint. Preserve those failures as unresolved instead of clipping.
        target = np.full(len(v), np.nan)
        for j in range(len(v)):
            try:
                target[j] = exact_native(s, contexts[0], v[j : j + 1])[0]
            except ValueError as point_error:
                if str(point_error) != str(exc):
                    raise
    usable = np.isfinite(logq) & np.isfinite(target)
    lw = np.full(len(v), -np.inf)
    lw[usable] = target[usable] - phys_logdet(s, v[usable]) - logq[usable]
    return {
        "v": v,
        "anchor": np.array(ids),
        "logq": logq,
        "native": target,
        "logweight": lw,
    }


def proposals(name):
    s = experiment()
    y = getobs(name)["y"]
    contexts, records, plans = charts(s, y)
    pd.DataFrame(records).to_csv(OUT / f"anchors_{name}.csv", index=False)
    (OUT / f"allocations_{name}.json").write_text(
        json.dumps(
            {
                k: {records[i]["anchor"]: p for i, p in d.items()}
                for k, d in plans.items()
            },
            indent=2,
        )
    )
    for ai, arch in enumerate(ARCHS):
        net = model(arch, 1, 8160, 17291)
        seed = (
            867191 + ai * 10000 + (0 if name == "GI01" else CASES.index(name) + 1) * 113
        )
        cached = {}
        for method, plan in plans.items():
            key = tuple(sorted(plan.items()))
            if key not in cached:
                cached[key] = draw_mixture(s, net, contexts, plan, seed)
            np.savez_compressed(OUT / f"{name}_{arch}_{method}.npz", **cached[key])


def evaluate(name):
    s = experiment()
    rf = qualified(name, PREVIOUS if name == "GI01" else OUT)
    ref = Reference(s, getchain(rf)) if rf else None
    rows = []
    for arch in ARCHS:
        for method in METHODS:
            with np.load(OUT / f"{name}_{arch}_{method}.npz") as d:
                v = d["v"]
                lw = d["logweight"]
                q = d["logq"]
                invalid_target = np.isnan(d["native"]).sum()
            w = weights(lw)
            halves = [weights(a) for a in np.split(lw, 2)]
            pg = v[:, 1] + v[:, 2] > 1
            unresolved = int((~np.isfinite(q)).sum())
            k = tail_index(lw)
            row = {
                "case": name,
                "arch": arch,
                "method": method,
                "raw_grazing": pg.mean(),
                "is_grazing": w @ pg,
                "ess": ess(w),
                "half_ess_min": min(map(ess, halves)),
                "max_weight": w.max(),
                "half_weight_max": max(h.max() for h in halves),
                "tail_k": k,
                "unresolved": unresolved,
                "invalid_target": int(invalid_target),
                "unsupported": int((~supported(s, v)).sum()),
            }
            row["stable"] = (
                row["ess"] >= 100
                and row["half_ess_min"] >= 30
                and row["half_weight_max"] <= 0.10
                and k < 0.7
                and unresolved == 0
                and invalid_target == 0
            )
            if ref:
                row["ref_grazing"] = (ref.raw[..., 1] + ref.raw[..., 2] > 1).mean()
                row["ref"] = rf.name
                p = physical_samples(s.row, v)
                for tag, score in [
                    ("raw", ref.score(p)),
                    ("is", ref.score(p, w)),
                    ("half0", ref.score(p[:HALF], halves[0])),
                    ("half1", ref.score(p[HALF:], halves[1])),
                ]:
                    row.update({tag + "_" + key: val for key, val in score.items()})
                row["validated"] = (
                    row["stable"]
                    and all(row[t + "_passed"] for t in ["is", "half0", "half1"])
                    and abs(row["is_grazing"] - row["ref_grazing"]) <= 0.1
                )
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / f"scores_{name}.csv", index=False)


def freeze():
    if not (OUT / "scores_GI01.csv").exists():
        raise RuntimeError("finish development first")
    files = [
        Path(__file__),
        Path(__file__).with_name("koi97_expanded.py"),
        Path(__file__).with_name("koi97_factorial_reference.py"),
        Path(__file__).with_name("koi97_branch_roundtrip.py"),
        Path(__file__).with_name("koi97_factorial_importance.py"),
        Path(__file__).with_name("koi97_factorial.py"),
        *(checkpoint(a, 1, 8160, 17291) for a in ARCHS),
    ]
    config = {
        "development": "GI01 only",
        "blocks": BLOCKS,
        "cases": CASES,
        "simulator": "factorial.block(20/21), untouched RNG indices; low and high boundary plus interior controls; same P2 and R1",
        "networks": "two frozen original 8160 training dataset 1 seed 17291 checkpoints",
        "allocation": "1/8 legacy + 7/8 uniform over best detectable candidate per side within 12.5 exact-native log target scan units of best",
        "ablation": METHODS,
        "proposal_draws": 2 * HALF,
        "reference": "independent seeds with archived reference protocol, 4 chains, Rhat<=1.01 min ESS>=400; proposal outcome is not used",
        "gate": "old 9D SW floor+.2 and rho,b medians <=.30 halfwidths; stable ESS>=100, halves ESS>=30, max half w<=.10, raw GPD k<.7, zero undefined q; pooled+both halves pass joint gate and pooled grazing mass within .10 of MCMC",
        "decision": "Require both architectures on all qualified fresh cases and no missing reference for advancement; small two-block study can only qualify a larger blind study.",
        "sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
    }
    file = OUT / "freeze.json"
    encoded = json.dumps(config, indent=2)
    if file.exists() and file.read_text() != encoded:
        raise ValueError("frozen sources/settings changed")
    file.write_text(encoded)


def generate():
    s = experiment()
    for i in BLOCKS:
        d = stack(block(s, i))
        np.savez_compressed(OUT / f"block{i}.npz", **d)
        for name, v, y in zip(d["case"], d["v"], d["y"]):
            np.savez(OUT / (name + ".npz"), v=v, y=y)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage", choices=["dev", "freeze", "generate", "proposal", "reference", "score"]
    )
    parser.add_argument("case", nargs="?", choices=CASES)
    a = parser.parse_args()
    t = perf_counter()
    if a.stage == "dev":
        proposals("GI01")
        evaluate("GI01")
    elif a.stage == "freeze":
        freeze()
    else:
        if not (OUT / "freeze.json").exists():
            raise RuntimeError("freeze first")
        if a.stage == "generate":
            generate()
        elif a.stage == "reference":
            reference(a.case, OUT, CASES, seed_offset=3781)
        elif a.stage == "proposal":
            proposals(a.case)
        elif a.stage == "score":
            evaluate(a.case)
    print(a.stage, a.case, round(perf_counter() - t, 2), flush=True)
