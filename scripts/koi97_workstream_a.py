"""Train fixed-budget paired models, run development case 345, then seal the blind design."""

import argparse
import hashlib
import json
import numpy as np
import torch
from koi97_bench_neural import TRAIN, make_model, fit, records, features, decode
from koi97_bench_compare import reference, comparisons
from koi97_expanded import orbit, physical_samples, save_json
from koi97_projection import Projection, OUT as ARCHIVE

OUT = ARCHIVE.parent / "koi97_workstream_a"
OUT.mkdir(exist_ok=True)
SEEDS = (17291, 52093, 78103)
STRATA = ("lower", "upper", "interior")
CASES = [f"{group}{i}" for group in STRATA for i in range(1, 4)]
BLIND_SEED = 930715


def variant(arch):
    return json.loads((ARCHIVE / f"R1_{arch}.json").read_text())["variant"]


def suffix(corrected, seed):
    return f"_{'corrected' if corrected else 'original'}_{seed}"


def train(s, arch):
    lock = OUT / "frozen.json"
    if lock.exists():
        archived = json.loads(lock.read_text())["checkpoints"]
        for file, h in archived.items():
            if file.startswith("R1_" + arch + "_") and digest(OUT / file) != h:
                raise ValueError("frozen checkpoint hash mismatch: " + file)
        return
    for corrected in (False, True):
        tr = records(s, TRAIN, corrected)
        val = records(s, ["validation"], corrected)
        assert len(tr[0]) == 8160
        assert all(torch.isfinite(t).all() for t in (*tr, *val))
        for seed in SEEDS:
            fit(s, arch, variant(arch), tr, val, suffix(corrected, seed), seed, OUT)


@torch.no_grad()
def samples(s, y, emb, arch, corrected, seed, n=4096, draw_seed=6311):
    model = make_model(arch, variant(arch))
    path = OUT / f"R1_{arch}_{variant(arch)}{suffix(corrected, seed)}.pt"
    model.load_state_dict(torch.load(path, weights_only=True))
    model.eval()
    torch.manual_seed(draw_seed)
    z = (
        model(torch.tensor(features(s, y, emb), dtype=torch.float32))
        .sample((n,))
        .double()
        .numpy()
    )
    v = decode(s, emb, z, corrected)
    rho, h, k, _ = orbit(s.row, v)
    from model import scaled_axis

    if not (
        np.isfinite(v).all()
        and (v >= s.raw.lo - 1e-10).all()
        and (v <= s.raw.hi + 1e-10).all()
        and (rho >= 2.1 - 1e-10).all()
        and (rho <= 3.4 + 1e-10).all()
        and (
            scaled_axis(rho, s.row["NEA_PERIOD"]) * (1 - np.hypot(h, k)) > 1 + v[:, 2]
        ).all()
    ):
        raise ValueError("nonphysical posterior sample")
    return v


def conflict(s, emb, v):
    trial = v.copy()
    trial[:, 0] = emb[0][0]
    lr = orbit(s.row, trial)[0]
    return np.mean((lr < 2.1) | (lr > 3.4))


def dev(s):
    with np.load(ARCHIVE / "independent.npz") as d:
        y = d["y"][345, 1]
    emb = s.embed(y)
    ref = reference("R1", "345")[0]
    refp = physical_samples(s.row, ref.reshape(-1, 9)).reshape(ref.shape)
    rows = []
    for arch in ("MDN", "NSF"):
        for seed in SEEDS:
            for corrected in (False, True):
                v = samples(s, y, emb, arch, corrected, seed)
                p = physical_samples(s.row, v)
                metrics = comparisons(refp, p, 45029)
                rows.append(
                    dict(
                        arch=arch,
                        seed=seed,
                        corrected=corrected,
                        conflict=conflict(s, emb, v),
                        q2=np.median(v[:, 4]),
                        sw=metrics["sw"],
                    )
                )
    save_json(
        OUT / "development.json",
        dict(reference_conflict=conflict(s, emb, ref.reshape(-1, 9)), rows=rows),
    )
    print(rows, flush=True)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze():
    files = sorted(OUT.glob("*.pt"))
    assert len(files) == 12 and (OUT / "development.json").exists()
    config = dict(
        train_n=8160,
        train_files={name: digest(ARCHIVE / (name + ".npz")) for name in TRAIN},
        validation_sha256=digest(ARCHIVE / "validation.npz"),
        seeds=SEEDS,
        architectures=["MDN", "NSF"],
        variants={a: variant(a) for a in ("MDN", "NSF")},
        checkpoints={f.name: digest(f) for f in files},
        blind_seed=BLIND_SEED,
        cases=CASES,
        development="archbench independent case 345 only",
        selection="log10 physical density in [2.1,2.125], [3.375,3.4], or [2.5,3.0]; third member of each edge also requires true apparent density beyond the corresponding physical limit",
        metrics="primary paired whitened 64-direction SW1, comparison to split reference; secondary incompatibility mass (plug-in diagnostic), q2 and rho median shifts, ridge quartile mass; seed variation",
        pilot_gate="both architectures: median across seeds of SW decreases for >=2/3 cases in EACH edge, median absolute conflict error falls in each edge, and interior median SW increase <= median split-chain SW floor. Require all Rhat<=1.01, min ESS>=400. Descriptive pilot, no population coverage conclusion.",
    )
    lock = OUT / "frozen.json"
    if lock.exists():
        assert json.loads(lock.read_text()) == json.loads(json.dumps(config))
    else:
        save_json(lock, config)


def blind(s):
    config = json.loads((OUT / "frozen.json").read_text())
    assert all(digest(OUT / k) == h for k, h in config["checkpoints"].items())
    for j, name in enumerate(CASES):
        rng = np.random.default_rng([BLIND_SEED, j])
        group = name[:-1]
        bounds = dict(lower=(2.1, 2.125), upper=(3.375, 3.4), interior=(2.5, 3.0))[
            group
        ]
        while True:
            v = s.prior(rng)
            lr = orbit(s.row, v)[0]
            if not bounds[0] <= lr <= bounds[1]:
                continue
            if name == "lower3" and v[0] >= 2.1:
                continue
            if name == "upper3" and v[0] <= 3.4:
                continue
            break
        base, d = s.simulate_flux(v, rng)
        y = s.compress(base + np.exp(v[-1]) * d)
        np.savez(OUT / (name + ".npz"), y=y, truth=v)
        # Save all predictions before MCMC comparisons.
        emb = s.embed(y)
        draws = {
            f"{arch}{suffix(c, seed)}": samples(s, y, emb, arch, c, seed)
            for arch in ("MDN", "NSF")
            for seed in SEEDS
            for c in (False, True)
        }
        np.savez_compressed(OUT / (name + "_neural.npz"), **draws)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("stage", choices=["MDN", "NSF", "dev", "freeze", "blind"])
    args = a.parse_args()
    if args.stage == "freeze":
        freeze()
    else:
        s = Projection("R1")
        if args.stage == "dev":
            dev(s)
        elif args.stage == "blind":
            blind(s)
        else:
            train(s, args.stage)
