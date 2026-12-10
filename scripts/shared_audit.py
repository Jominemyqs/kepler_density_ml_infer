"""Audit the delivered, retained rows without re-extracting archive observations."""

import numpy as np
from scipy.stats import ks_2samp
from astropy.io import fits
from archive import write
from shared_segments import FILE, OUT, detrend, eccentricity


def run():
    OUT.mkdir(exist_ok=True)
    inventory = []
    prior = []
    rng = np.random.default_rng(169)
    with fits.open(FILE) as hd:
        T = hd["TARGETS"].data
        S = hd["SEGMENTS"].data
        used = S[S["USED"]]
        index = {(s["KOI"], s["EPOCH"]): s["POLY_ORDER"] for s in used}
        assert len(index) == len(used) and used["KEPT"].all()
        for r in T:
            name = r["KOI"]
            a = hd[name].data
            d = {k: np.array(a[k]) for k in a.names}
            ep = d["EPOCH"]
            g = np.split(np.arange(len(a)), np.flatnonzero(np.diff(ep)) + 1)
            assert len(g) == r["NSEG_USED"] and len(set(ep)) == len(g)
            t = d["DT"]
            flag = d["FLAG"]
            ok = flag == 0
            outside = ok & ~d["IN_TRANSIT"]
            assert np.all(abs(t) < r["T_OOT"]) and np.array_equal(
                abs(t) < r["T_HALF"], d["IN_TRANSIT"]
            )
            assert np.allclose(
                detrend.windows(r["NEA_DURATION_HR"] / 24), [r["T_HALF"], r["T_OOT"]]
            )
            assert np.allclose(
                d["TIME"] - t,
                r["NEA_T0_BKJD"] + ep * r["NEA_PERIOD"],
                rtol=0,
                atol=1e-8,
            )
            assert (
                np.isfinite(t + d["FLUX_DET"] + d["FLUX_DET_ERR"]).all()
                and min(d["FLUX_DET_ERR"]) > 0
            )
            assert np.array_equal(d["FLUX"] / d["TREND"], d["FLUX_DET"]) or np.allclose(
                d["FLUX"] / d["TREND"], d["FLUX_DET"], rtol=1e-12
            )
            assert np.allclose(d["FLUX_ERR"] / d["TREND"], d["FLUX_DET_ERR"], rtol=2e-7)
            kept = order = bits = 0
            diff = 0.0
            yy = []
            zz = []
            for i in g:
                seg = detrend.process_segment(
                    t[i],
                    d["FLUX"][i],
                    d["FLUX_ERR"][i],
                    r["T_HALF"],
                    r["T_OOT"],
                    r["USE_CADENCE"],
                    (flag[i] & 4) != 0,
                )
                kept += seg["KEPT"]
                bits += np.count_nonzero(seg["FLAG"] != (flag[i] & 5))
                if seg["KEPT"]:
                    order += seg["POLY_ORDER"] != index[name, ep[i[0]]]
                    diff = max(diff, max(abs(seg["FLUX_DET"] - d["FLUX_DET"][i])))
                pair = (
                    outside[i][1:]
                    & outside[i][:-1]
                    & (np.diff(t[i]) < 1.5 * detrend.CAD[r["USE_CADENCE"]])
                )
                z = (d["FLUX_DET"][i] - 1) / d["FLUX_DET_ERR"][i]
                yy.extend(z[:-1][pair])
                zz.extend(z[1:][pair])
            inventory.append(
                dict(
                    koi=name,
                    kic=r["KIC"],
                    group=r["SAMPLE"],
                    cadence=r["USE_CADENCE"],
                    segments=len(g),
                    points=len(t),
                    clean=int(ok.sum()),
                    flag1=sum((flag & 1) != 0),
                    flag2=sum((flag & 2) != 0),
                    flag4=sum((flag & 4) != 0),
                    replay_rejected=len(g) - kept,
                    order_differences=order,
                    flag_differences=bits,
                    max_flux_difference=diff,
                    oot_mean_z2=np.mean(
                        ((d["FLUX_DET"][outside] - 1) / d["FLUX_DET_ERR"][outside]) ** 2
                    ),
                    oot_lag1=np.corrcoef(yy, zz)[0, 1],
                )
            )
            if r["SAMPLE"] == "occultation":
                orig = eccentricity(r, rng, 20000)
                e = np.linalg.norm(orig, axis=1)
                approx = rng.normal(
                    [r["PRIOR_SQECOSW_MU"], r["PRIOR_SQESINW_MU"]],
                    [r["PRIOR_SQECOSW_SIG"], r["PRIOR_SQESINW_SIG"]],
                    (20000, 2),
                )
                e2 = (approx**2).sum(1)
                prior.append(
                    dict(
                        koi=name,
                        e50_original=np.median(e),
                        e50_approx=np.median(e2),
                        e_KS=ks_2samp(e, e2).statistic,
                        frac_unbound=(e2 >= 1).mean(),
                    )
                )
    write(OUT / "inventory.csv", inventory)
    write(OUT / "eccentricity.csv", prior)


if __name__ == "__main__":
    run()
