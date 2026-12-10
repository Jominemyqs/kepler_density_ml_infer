"""Sequential same-machine benchmark including deterministic fitting and posterior draws."""

import json
import platform
from time import perf_counter
import numpy as np
import torch
from koi97_bench_neural import Neural, TRAIN
from koi97_projection import Projection, OUT, ARCHIVE, TEMPLATE
from koi97_expanded import save_json
from koi97_expanded_stress import donor_windows


def main():
    out = {}
    for rep in ("R0", "R1"):
        s = Projection(rep)
        yy = s.real
        for arch in ("MDN", "NSF"):
            net = Neural(s, arch)
            emb = s.embed(yy)
            net.sample(yy, emb, 1024, 1)
            times = []
            for j in range(25):
                t = perf_counter()
                emb = s.embed(yy)
                a = perf_counter()
                net.sample(yy, emb, 1024, 7101 + j)
                times.append([a - t, perf_counter() - a])
            arr = np.array(times)
            out[f"{rep}_{arch}"] = dict(
                median_seconds=np.median(arr, axis=0),
                latency1024=np.median(arr.sum(1)),
                trials=25,
            )
    t = perf_counter()
    r0, r1 = Projection("R0"), Projection("R1")
    init = perf_counter() - t
    start = perf_counter()
    for i in range(64):
        rng = np.random.default_rng([614134, i])
        v = r0.prior(rng)
        base, d = r0.simulate_flux(v, rng)
        y = base + np.exp(v[-1]) * d
        yy = r0.compress(y)
        emb = r0.embed(yy)
        p = r1.compress(y)
        r1.scatter_cdf(p[: r1.nb], p[r1.nb :])
    out["paired_simulation_and_fit_64_s"] = perf_counter() - start
    out["init_s"] = init
    out["threads"] = torch.get_num_threads()
    out["machine"] = platform.machine()
    out["platform"] = platform.platform()
    save_json(OUT / "latency.json", out)
    config = json.loads((ARCHIVE / "configuration.json").read_text())
    config.pop("fixed_sd", None)
    config.pop("network_seed", None)
    config.update(
        priors={
            "uniform": {
                "log10_rho_kg_m3": [2.1, 3.4],
                "b": [0.15, 0.85],
                "radius_ratio": [0.055, 0.12],
                "q1": [0, 1],
                "q2": [0, 1],
                "offset_seconds": [-300, 300],
                "ln_depth_sd": [-8, -2],
            },
            "standardized_eclipse": "independent N(0,1) with side-dependent measurement scales, conditioned on support",
            "eclipse_measurements": {
                k: float(s.row[k])
                for base in ("ECOSW", "ESINW")
                for k in (base, base + "_ELO", base + "_EUP")
            },
            "apparent_log10rho_bounds": [1.4, 4.1],
            "detached": "a/R_star * (1-e) > 1 + Rp/R_star",
        },
        benchmarks=["R0_MDN", "R0_NSF", "R1_MDN", "R1_NSF"],
        template=TEMPLATE,
        train_shards={n: json.loads((OUT / (n + ".json")).read_text()) for n in TRAIN},
        new_test_seed=1602,
        n_test=512,
        n_validation=256,
        validation_seed=442,
        model_seed=17291,
        target_stage="B, inferred dispersion",
        empirical_noise_quarters=[6, 7],
        empirical_block_length=32,
        donor_bank_windows={q: len(donor_windows(s, q)) for q in (6, 7)},
        source_configuration="../koi97_expanded_npe/configuration.json",
        conditioning="Actual SC times, errors and outer data beyond 0.20 days",
        inference_measure="d rho (kg/m3) d b d radius_ratio d q1 d q2 d h d k d epoch_seconds d s_d",
        support="Split-normal standardized eclipse coordinates restricted to +/-12; log density physical and apparent boxes intersected",
        architecture_selection="Best validation physical NLL across two configurations; 65 epochs max, patience 9, batch 128, AdamW lr .001",
        statistical_reference_gate="max rank split/folded Rhat <=1.01 and min integrated autocorrelation ESS >=400",
    )
    save_json(OUT / "configuration.json", config)


if __name__ == "__main__":
    main()
