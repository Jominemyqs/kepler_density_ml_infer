"""Surrogate-guided MH with exact R1 likelihood correction and independent chains."""

import argparse
from time import perf_counter
import emcee
import numpy as np
from scipy.linalg import eigh
from scipy.sparse import coo_matrix
from koi97_ablate import diagnostics
from koi97_bench_refine import intensity_coords, intensity_decode
from koi97_models import Transit
from koi97_expanded import orbit, physical_samples, save_json
from koi97_workstream_a import OUT, CASES, Projection


class FastTarget:
    """Fixed covariance loadings and a coarse transit interpolant for cheap proposals."""

    def __init__(self, s, y, center):
        self.s = s

        def covariance(sd):
            v = center.copy()
            v[-1] = sd
            _, cov, cross, var = s.gaussian(v)
            return np.block([[cov, cross], [cross.T, np.diag(var)]])

        B = covariance(-50.0)
        lam, U = eigh(covariance(0.0) - B, B)
        self.lam = lam.clip(min=0)
        grid = s.raw.knots[::12]
        assert grid[-1] == s.raw.knots[-1]
        self.transit = Transit(s.row, grid)
        self.transit.density_bounds = s.raw.transit.density_bounds
        ix = np.searchsorted(grid, s.t).clip(1, len(grid) - 1) - 1
        frac = (s.t - grid[ix]) / (grid[ix + 1] - grid[ix])
        projrows = np.where(s.bin < s.central, s.bin, s.bin - 1)
        wing = s.bin != s.central
        rows = np.r_[projrows[wing], s.nb - 1 + s.ev]
        index = np.r_[ix[wing], ix]
        a = np.r_[frac[wing], frac]
        weights = np.r_[(s.w / s.den[s.bin])[wing], s.w * s.template[s.bin] / s.D[s.ev]]
        op = coo_matrix(
            (
                np.r_[weights * (1 - a), weights * a],
                (np.tile(rows, 2), np.r_[index, index + 1]),
            ),
            shape=(len(B), len(grid)),
        ).toarray()
        self.design = np.ascontiguousarray(U.T @ op)
        self.obs = U.T @ np.concatenate(s.independent_coordinates(y - 1))
        # Anchor the coarser mean to the exact one at a feasible central point.
        accurate = np.concatenate(s.independent_coordinates(s.gaussian(center)[0] - 1))
        approx = self.transit.evaluate(s.raw.names, center) - 1
        self.obs -= U.T @ accurate - self.design @ approx

    def loglike(self, v):
        res = self.obs - self.design @ (self.transit.evaluate(self.s.raw.names, v) - 1)
        var = 1 + self.lam * np.exp(2 * v[-1])
        return -0.5 * np.sum(res * res / var + np.log(var))


def run(
    s,
    name,
    steps,
    *,
    directory=OUT,
    case_index=None,
    chain_label=None,
    density_tilt=0.0,
    coordinates=None,
    proposal_samples=None,
):
    start = perf_counter()
    idx = CASES.index(name) if case_index is None else case_index
    rng = np.random.default_rng(96751 + idx + steps)
    y = np.load(directory / (name + ".npz"))["y"]
    if proposal_samples is None:
        with np.load(directory / (name + "_neural.npz")) as d:
            donor = np.concatenate(
                [d["MDN_corrected_17291"][::4], d["NSF_corrected_17291"][::4]]
            )
    else:
        donor = np.asarray(proposal_samples)
    center = donor[
        np.argmin(np.sum(((donor - np.median(donor, 0)) / donor.std(0)) ** 2, axis=1))
    ]
    fast = FastTarget(s, y, center)
    encode, decode = intensity_coords, intensity_decode
    if coordinates is not None:
        encode, decode = coordinates.encode, coordinates.decode
        donor = np.concatenate([donor, coordinates.starts])
    donor = encode(s, None, donor)[0]

    def cheap(raw):
        v = decode(s, None, raw)
        ok = ((v > s.raw.lo) & (v < s.raw.hi)).all(1)
        lp = np.full(len(raw), -np.inf)
        for j in np.flatnonzero(ok):
            try:
                lp[j] = fast.loglike(v[j]) - 0.5 * np.sum(
                    (v[j, 5:7] / s.eclipse_scale) ** 2
                )
            except ValueError:
                pass
        if ok.any():
            lp[ok] -= encode(s, None, v[ok])[1]
            if density_tilt:
                lp[ok] += density_tilt * (orbit(s.row, v[ok])[0] - 2.37)
        return lp

    valid = donor[np.isfinite(cheap(donor))]
    warm = emcee.EnsembleSampler(
        36,
        9,
        cheap,
        vectorize=True,
        moves=[(emcee.moves.DEMove(), 0.85), (emcee.moves.StretchMove(), 0.15)],
    )
    warm.random_state = np.random.RandomState(777 + idx + steps).get_state()
    warm.run_mcmc(
        valid[rng.choice(len(valid), 36, replace=False)],
        650,
        skip_initial_state_check=True,
    )
    pool = warm.get_chain(discard=250, flat=True)

    # A reversible mixture of symmetric differential random walks on raw intensity coordinates.
    # Multiple cheap moves followed by one exact correction is also reversible.
    def exact_delta(raw):
        vs = decode(s, None, raw)
        return np.array([s.loglike(v, y) - fast.loglike(v) for v in vs])

    # Whitening only for nearest-neighbour pilot proposals. All increments are state-independent.
    from scipy.spatial import cKDTree

    white = np.linalg.solve(
        np.linalg.cholesky(np.cov(pool.T)), (pool - pool.mean(0)).T
    ).T
    near = cKDTree(white).query(white, k=32)[1]
    state = pool[rng.integers(len(pool), size=4)].copy()
    lp = cheap(state)
    delta = exact_delta(state)
    chains = np.empty((4, steps, 9))
    stage1 = stage2 = moved = 0
    for t in range(steps):
        trial = state.copy()
        score = lp.copy()
        for _ in range(18):
            a = rng.integers(len(pool), size=4)
            b = rng.integers(len(pool), size=4)
            local = rng.random(4) < 0.5
            b[local] = near[a[local], rng.integers(1, 32, size=local.sum())]
            # Random sign symmetrizes even the directed k-nearest-neighbour differences.
            scale = rng.choice([-1.0, 1.0], size=(4, 1)) * rng.choice(
                [0.20, 0.58, 1.0], size=(4, 1)
            )
            cand = trial + scale * (pool[a] - pool[b])
            q = cheap(cand)
            yes = np.log(rng.random(4)) < q - score
            trial[yes] = cand[yes]
            score[yes] = q[yes]
            stage1 += yes.sum()
        nd = exact_delta(trial)
        yes = np.log(rng.random(4)) < nd - delta
        moved += np.sum(yes & np.any(trial != state, 1))
        state[yes] = trial[yes]
        lp[yes] = score[yes]
        delta[yes] = nd[yes]
        stage2 += yes.sum()
        chains[:, t] = decode(s, None, state)
    chains = chains[:, steps // 5 :]
    phys = physical_samples(s.row, chains.reshape(-1, 9)).reshape(chains.shape)
    rh, ess = diagnostics(phys)
    tag = f"{name}_{chain_label or 'delayed'}{steps}"
    np.savez_compressed(directory / (tag + ".npz"), v=chains)
    save_json(
        directory / (tag + ".json"),
        dict(
            steps=steps,
            seed=96751 + idx + steps,
            density_tilt=density_tilt,
            rhat=rh,
            ess=ess,
            accept=[moved / (4 * steps)],
            warm_accept=np.mean(warm.acceptance_fraction),
            cheap_accept=stage1 / (18 * 4 * steps),
            exact_accept=stage2 / (4 * steps),
            seconds=perf_counter() - start,
            passed=bool(max(rh) <= 1.01 and min(ess) >= 400),
        ),
    )
    print(tag, max(rh), min(ess), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=CASES)
    p.add_argument("--steps", type=int, default=2400)
    args = p.parse_args()
    run(Projection("R1"), args.name, args.steps)
