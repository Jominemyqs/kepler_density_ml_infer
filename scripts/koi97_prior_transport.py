"""Independent, polynomial-transport MH cross-check for hard prior-audit examples."""

import argparse
import numpy as np
from koi97_bench_transport import run_target
from koi97_prior_audit import OUT, design


def transport(key, name, n):
    s = design(key)
    dest = OUT / key
    pilot_lengths = (1600, 3600) if key == "P2" and name == "grazing" else (1600,)
    paths = [dest / f"{name}_delayed{steps}.npz" for steps in pilot_lengths]
    vals = [np.load(f)["v"].reshape(-1, 9)[::4] for f in paths]
    if not vals:
        raise ValueError("run initial reference first")
    y = np.load(dest / (name + ".npz"))["y"]
    coordinates = None
    if n == 12000 and key == "P1":
        from koi97_prior_grazing import GrazingCoordinates

        coordinates = GrazingCoordinates(s, y)
        for pilot in (f"{name}_profile4000.npz", f"{name}_transport9600.npz"):
            path = dest / pilot
            with np.load(path) as d:
                vals.append(d[d.files[0]].reshape(-1, 9)[::5])
            paths.append(path)
    run_target(
        s,
        y,
        np.concatenate(vals),
        n,
        345198 + n,
        name,
        dest,
        [f.name for f in paths],
        coordinates,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("setting")
    p.add_argument("name")
    p.add_argument("--steps", type=int, default=4800)
    a = p.parse_args()
    transport(a.setting, a.name, a.steps)
