"""Record observability of held-out event depths, separately from the frozen blind gate."""
import numpy as np
import pandas as pd
from scipy.stats import chi2
from stageb_sampler import OUT
from stageb_assess import take
from stageb_blind import blind_paths
from stageb_windows import EventTarget


def run():
    design = pd.read_csv(OUT/'blind_design.csv')
    rows = []
    for host in design[design.route == 'full'].itertuples():
        for mode in ['source', 'circular', 'unit']:
            path = OUT/'chains'/f'C_{host.kic}_{mode}_full.npz'
            if not path.exists():
                continue
            x, _, _ = take(path)
            with blind_paths():
                target = EventTarget(host.kic, 'full', 'test', mode)
            sizes, tails, minima, zeros = [], [], [], []
            for draw in x:
                v, p, _ = target.decode(draw)
                grid = target.win.grid(v[0],p[3])
                _, a, g = target.win.terms(grid)
                # g is the whitened squared norm of the event's transit-depth template.
                usable = g > 1e-12
                n = int(usable.sum())
                sizes.append(n)
                minima.append(g.min())
                zeros.append((g == 0).sum())
                if n:
                    q = np.sum(a[usable]**2 / (g[usable]*(1 + p[-1]**2*g[usable])))
                    tails.append(chi2.sf(q, n))
            rows.append(dict(host=host.host, mode=mode, test_events=target.win.n, draws=len(x),
                min_observable=min(sizes), median_observable=np.median(sizes), max_observable=max(sizes),
                draws_with_exact_zero=int(np.count_nonzero(zeros)), min_precision=min(minima),
                valid_draws=len(tails), diagnostic_depth_upper_tail=np.mean(tails) if tails else np.nan))
    pd.DataFrame(rows).to_csv(OUT/'blind_depth_observability.csv',index=False)

if __name__ == '__main__':
    run()

