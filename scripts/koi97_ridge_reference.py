"""Four-chain exact safe-R1 references; neural draws only initialize the sampler."""

import argparse
import json
import numpy as np
import torch
from koi97_ridge import OUT, CASES, experiment, load, ARCHS
from koi97_robust import network
from koi97_bench_neural import decode
from koi97_prior_grazing import GrazingCoordinates
from koi97_workstream_delayed import run
from koi97_bench_transport import run_target
from koi97_robust_evaluate import getchain


def attempts(name):
    ledger = []
    for f in sorted(OUT.glob(f"{name}_*.json")):
        d = json.loads(f.read_text())
        if "rhat" in d:
            ledger.append((f, d))
    return ledger


def qualified(name):
    good = [(f, d) for f, d in attempts(name) if d["passed"]]
    return max(good, key=lambda t: min(t[1]["ess"]))[0] if good else None


def recovery(name):
    # An independent local kernel complements transport proposals on a curved ridge.
    # Use only the first two discarded reference attempts for its fixed proposal.
    initial = [OUT / f"{name}_delayed2800.json", OUT / f"{name}_transport4800.json"]
    if not all(f.exists() for f in initial):
        return
    if any(json.loads(f.read_text())["passed"] for f in initial):
        return
    if (OUT / f"{name}_local6400.json").exists():
        return
    s = experiment()
    with np.load(OUT / f"{name}.npz") as data:
        coord = GrazingCoordinates(s, data["y"])
    parts = [getchain(f).reshape(-1, 9) for f in initial]
    donor = np.concatenate([p[np.linspace(0, len(p)-1, 1024, dtype=int)] for p in parts])
    run(s, name, 6400, directory=OUT, case_index=32100 + CASES.index(name),
        chain_label="local", coordinates=coord, proposal_samples=donor)


def final_transport(name):
    # Keep the input pilots fixed even if a concurrent local recovery completes.
    files = [OUT / f"{name}_{tag}.json" for tag in ("delayed2800", "transport4800", "transport9600")]
    if (OUT / f"{name}_transport16000.json").exists() or not all(f.exists() for f in files):
        return
    if any(json.loads(f.read_text())["passed"] for f in files):
        return
    s = experiment()
    with np.load(OUT / f"{name}.npz") as data:
        y = data["y"]
    pilots = np.concatenate([getchain(f).reshape(-1, 9)[::3] for f in files])
    run_target(s, y, pilots, 16000, 122888 + CASES.index(name), name, OUT,
               [f.name for f in files], GrazingCoordinates(s, y))


@torch.no_grad()
def reference(name):
    if qualified(name):
        return
    s = experiment()
    d = load("cases")
    i = CASES.index(name)
    y = d["y"][i]
    # Transferred short-window models provide rough initial proposals only.
    emb = (d["c"][i], d["L"][i], None, d["cdf"][i])
    x = torch.tensor(d["x"][i], dtype=torch.float32)
    donors = {}
    for a in ARCHS:
        m = network("best", a, 17291)
        torch.manual_seed(51104 + i)
        donors[f"{a}_corrected_17291"] = decode(
            s, emb, m(x).sample((2048,)).double().numpy(), True
        )
    np.savez_compressed(OUT / (name + "_neural.npz"), **donors)
    profile = name.startswith(("grazing", "near"))
    coord = GrazingCoordinates(s, y) if profile else None
    steps = 2800 if profile else 2000
    if not attempts(name):
        run(s, name, steps, directory=OUT, case_index=21600 + i, coordinates=coord)
    for n in [4800, 9600]:
        if qualified(name):
            break
        if (OUT / f"{name}_transport{n}.json").exists():
            continue
        files = [f for f, _ in attempts(name)]
        pilots = np.concatenate([getchain(f).reshape(-1, 9)[::3] for f in files])
        run_target(
            s, y, pilots, n, 106888 + n + i, name, OUT, [f.name for f in files], coord
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=CASES)
    recovery_flags = p.add_mutually_exclusive_group()
    recovery_flags.add_argument("--local-recovery", action="store_true")
    recovery_flags.add_argument("--final-transport", action="store_true")
    args = p.parse_args()
    if args.local_recovery:
        recovery(args.name)
    elif args.final_transport:
        final_transport(args.name)
    else:
        reference(args.name)
