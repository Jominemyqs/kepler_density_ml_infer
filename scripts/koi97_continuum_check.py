"""Held-block diagnostics for the inherited event polynomials on actual outer flux."""

import numpy as np
import pandas as pd
from koi97_robust import OUT
from koi97_window import safe_design
from scipy.linalg import cho_factor, cho_solve


def check():
    s, guard = safe_design()
    m = s.raw
    rows = []
    for i, X in zip(m.blocks, m.bases):
        for cutoff in (0.2, guard):
            eligible = np.flatnonzero(abs(m.t[i]) > cutoff)
            # Split contiguous SC sequences before blocking; avoid crossing left and right wings.
            groups = np.split(
                eligible, np.flatnonzero(np.diff(m.t[i][eligible]) > 0.0015) + 1
            )
            hold = np.concatenate(
                [g[(np.arange(len(g)) // 12) % 4 == 1] for g in groups]
            )
            train = np.setdiff1d(eligible, hold)
            if len(hold) < 2:
                continue
            c = np.zeros(X.shape[1])
            c[0] = 1.0
            A = X[train]
            B = X[hold]
            cov = np.linalg.inv(A.T @ A + np.eye(len(c)) / 0.05**2)
            mean = c + cov @ (A.T @ (m.y[i[train]] / m.s[i[train]] - A @ c))
            z = m.y[i[hold]] / m.s[i[hold]] - B @ mean
            pp = B @ cov @ B.T + np.eye(len(z))
            q = z @ cho_solve(cho_factor(pp), z)
            rows.append(
                dict(
                    epoch=int(m.epoch[i[0]]),
                    cutoff=cutoff,
                    order=len(c) - 1,
                    n=len(z),
                    chi2_per_point=q / len(z),
                    covered95=np.mean(abs(z) <= 1.96 * np.sqrt(np.diag(pp))),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "continuum_holdout.csv", index=False)


if __name__ == "__main__":
    check()
