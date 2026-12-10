"""Generate the geometry stress-test report from the saved samples and scores."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from koi97_bench_corners import corner
from koi97_expanded import physical_samples, NAMES
from koi97_prior_audit import valid
from koi97_ridge import OUT, CASES, MODES, experiment
from koi97_ridge_reference import qualified, attempts
from koi97_robust_evaluate import getchain


COLORS = {"base": "#ad623c", "ridge": "#3b728d", "joint": "#247457"}
REPORT = OUT.parents[1] / "reports" / "koi97_ridge_validation.md"


def table(labels, rows):
    def row(items):
        return "| " + " | ".join(map(str, items)) + " |"
    return "\n".join([row(labels), row(["---"] * len(labels)), *map(row, rows)])


def coverage_contrasts(df):
    rows = []
    rng = np.random.default_rng(713988)
    for param in ("rho_kg_m3", "b", "q2", "radius_ratio", "depth_sd"):
        hits = df[df.param == param].pivot_table(index="case", columns="mode", values="hit")
        for method, control in (("ridge", "base"), ("joint", "ridge"), ("joint", "base")):
            delta = (hits[method] - hits[control]).to_numpy()
            blocks = rng.integers(len(delta), size=(2000, len(delta)))
            lo, hi = np.quantile(delta[blocks].mean(axis=1), [.025, .975])
            rows.append([param, method, control, delta.mean(), lo, hi])
    frame = pd.DataFrame(rows, columns=["param", "variant", "control", "difference", "lo", "hi"])
    frame.to_csv(OUT / "paired_coverage.csv", index=False)
    return frame


def figures(joint, df, names):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
    ax = axes[0]
    for off, mode in enumerate(MODES):
        g = joint[joint["mode"] == mode].groupby("case").sw.agg(["min", "median", "max"]).loc[names]
        ax.errorbar(np.arange(len(names)) + (off - 1) * .18, g["median"],
                    yerr=[g["median"] - g["min"], g["max"] - g["median"]],
                    fmt=".", color=COLORS[mode], label=mode)
    ax.plot(np.arange(len(names)), joint.groupby("case").floor.first().loc[names],
            "_", color="black", label="split reference")
    ax.set_xticks(range(len(names)), names, rotation=35, ha="right")
    ax.set_yscale("log")
    ax.set_ylabel("Whitened 9D sliced Wasserstein")
    ax.legend(fontsize=8)
    percentiles = np.linspace(0, 1, 101)
    for param, ax in zip(("q2", "depth_sd"), axes[1:]):
        for mode in MODES:
            x = df[(df["mode"] == mode) & (df.param == param)]
            ranks = (x["rank"] + .5) / 513
            ax.plot(percentiles, np.quantile(ranks, percentiles), color=COLORS[mode])
        ax.plot([0, 1], [0, 1], "k:", lw=.8)
        ax.set(xlabel="Uniform quantile", ylabel=f"{param} normalized rank quantile")
    fig.savefig(OUT / "ridge_validation.png", dpi=165)
    plt.close(fig)

    s = experiment()
    links = []
    for name in ("grazing1", "grazing2", "near1", "lower1"):
        ref = qualified(name)
        if ref is None:
            incomplete = attempts(name)
            if incomplete:
                # Disclose disagreement between chains without using them to score NPE.
                f, _ = max(incomplete, key=lambda p: min(p[1]["ess"]))
                raw = getchain(f)
                groups = {f"Chain {i+1}": physical_samples(s.row, chain) for i, chain in enumerate(raw)}
                for chain in groups.values():
                    chain[:, 8] *= 100
                palette = dict(zip(groups, ("#202020", "#ad623c", "#3b728d", "#247457")))
                fig = corner(groups, None, [1, 4, 2, 8], f"{name}  ·  reference failed convergence",
                             colors=palette)
                filename = f"mixing_{name}.png"
                fig.savefig(OUT / filename, dpi=155)
                plt.close(fig)
                links.append(f"[{name} 未收敛链](../results/koi97_ridge/{filename})")
            continue
        samples = {"MCMC": physical_samples(s.row, getchain(ref).reshape(-1, 9))}
        for mode in MODES:
            with np.load(OUT / f"post_train1_NSF_{mode}.npz") as data:
                samples[mode] = physical_samples(s.row, data[name])
        with np.load(OUT / (name + ".npz")) as obs:
            truth = physical_samples(s.row, obs["v"][None])[0]
        for draws in samples.values():
            draws[:, 8] *= 100  # Display units used by the common corner utility.
        truth[8] *= 100
        fig = corner(samples, truth, [1, 4, 2, 8],
                     f"KOI-97.01  ·  {name}  ·  NSF, first training set",
                     colors={"MCMC": "#202020", **COLORS})
        filename = f"corner_{name}.png"
        fig.savefig(OUT / filename, dpi=155)
        plt.close(fig)
        links.append(f"[{name}](../results/koi97_ridge/{filename})")
    return " · ".join(links)


def chain_stability(names):
    s = experiment()
    rows = []
    for name in names:
        chosen = qualified(name)
        raw = getchain(chosen)
        if not valid(s, raw.reshape(-1, 9)).all():
            raise ValueError(f"Reference outside physical support: {chosen.name}")
        ref = physical_samples(s.row, raw.reshape(-1, 9))
        lo, median, hi = np.quantile(ref, [.16, .5, .84], axis=0)
        for f in sorted(OUT.glob(f"{name}_*.json")):
            info = json.loads(f.read_text())
            if not info.get("passed"):
                continue
            for n, chain in enumerate(getchain(f)):
                med = np.median(physical_samples(s.row, chain), axis=0)
                for k, delta in zip(NAMES, (med - median) / ((hi - lo) / 2)):
                    rows.append([name, f.name, f == chosen, n, k, delta])
    result = pd.DataFrame(rows, columns="case attempt selected chain param median_shift_halfwidths".split())
    result.to_csv(OUT / "chain_stability.csv", index=False)
    return result.median_shift_halfwidths.abs().max()


def report():
    joint = pd.read_csv(OUT / "joint.csv")
    refs = pd.read_csv(OUT / "convergence.csv")
    intervals = pd.read_csv(OUT / "intervals.csv")
    mcmc = pd.read_csv(OUT / "mcmc_intervals.csv")
    contact = pd.read_csv(OUT / "contact_conditioned.csv")
    predictive = pd.read_csv(OUT / "predictive.csv")
    dev = pd.read_csv(OUT / "development.csv")
    cfg = json.loads((OUT / "freeze.json").read_text())
    s = experiment()
    truths = []
    for name in CASES:
        with np.load(OUT / f"{name}.npz") as obs:
            truth = physical_samples(s.row, obs["v"][None])[0]
        truths.append([name, 1 - truth[1] - truth[2], *truth])
    pd.DataFrame(truths, columns=["case", "grazing_margin", *NAMES]).to_csv(
        OUT / "stress_cases.csv", index=False
    )
    density_truth = {row[0]: row[2] for row in truths}
    df = pd.concat([pd.read_csv(OUT / f"train{i}_ranks.csv.gz") for i in (1, 2)])
    df = df.query("split == 'blind'").copy()
    df["hit"] = df.truth.between(df.lo68, df.hi68)
    paired = coverage_contrasts(df)
    bd = dev[dev.shape_band].groupby("method").agg(n=("q2", "size"), q2=("q2", "median"),
                                                    ll=("loglike", "median"))
    names = [n for n in CASES if n in set(joint.case)]
    max_chain_shift = chain_stability(names)
    missing = [n for n in CASES if n not in names]
    links = figures(joint, df, names)
    selected = refs[refs.selected]
    joint_rows, contact_rows, tail_rows = [], [], []
    for name in names:
        g = joint[joint.case == name]
        by = g.groupby("mode")[["sw", "sw4", "q2_mass_error"]].median()
        joint_rows.append([name, *[f"{by.loc[m, 'sw']:.2f}" for m in MODES],
                           f"{g.floor.iloc[0]:.2f}",
                           f"{by.loc['base', 'sw4']:.2f} → {by.loc['joint', 'sw4']:.2f}",
                           f"{g.floor4.iloc[0]:.2f}",
                           f"{100*by.loc['base', 'q2_mass_error']:.0f} → {100*by.loc['joint', 'q2_mass_error']:.0f}"])
        band = contact[contact.case == name]
        ref = band[band.method == "MCMC"].iloc[0]
        methods = band.groupby("method")[["frac", "q2"]].median()
        contact_rows.append([name, f"{ref.frac:.2f}",
                             f"{methods.loc['base', 'frac']:.2f} → {methods.loc['joint', 'frac']:.2f}",
                             f"{ref.q2:.3f}",
                             f"{methods.loc['base', 'q2']:.3f} → {methods.loc['joint', 'q2']:.3f}"])
        sd = intervals.query("case == @name and param == 'depth_sd'").groupby("mode").p975.median()
        ref_sd = mcmc.query("case == @name and param == 'depth_sd'").p975.item()
        tail_rows.append([name, f"{100*ref_sd:.2f}", *[f"{100*sd[m]:.2f}" for m in MODES]])
    rows = []
    for (arch, mode), g in joint.groupby(["arch", "mode"]):
        blind = df[(df.arch == arch) & (df["mode"] == mode)]
        coverage = blind.groupby("param").hit.mean()
        sd = blind[blind.param == "depth_sd"]
        upper = (sd.truth > sd.hi95).mean()
        rows.append([arch, mode, f"{g.sw.median():.2f}", f"{int(g.gate.sum())}/{len(g)}",
                     *[f"{100*coverage[p]:.1f}%" for p in ("rho_kg_m3", "q2", "depth_sd")],
                     f"{100*upper:.1f}%", f"{sd.nll.mean():.2f}"])
    totals = joint.groupby("mode").gate.agg(["sum", "size"])
    train = sum(json.loads(f.read_text())["seconds"] for f in OUT.glob("R1_*.json"))
    prep = sum(json.loads(f.read_text())["seconds"] for f in OUT.glob("train*_*.json")
               if f.name.split("_")[1].isdigit())
    q2 = df[df.param == "q2"]
    width_rows = []
    for name in names:
        target = mcmc.query("case == @name and param == 'q2'").iloc[0]
        for mode in ("base", "joint"):
            sample = intervals.query("case == @name and param == 'q2' and mode == @mode")
            ratios = (sample.p84 - sample.p16) / (target.p84 - target.p16)
            width_rows.append([name, mode, ratios.median(), ratios.min(), ratios.max()])
    widths = pd.DataFrame(width_rows, columns="case mode median_ratio min_ratio max_ratio".split())
    widths.to_csv(OUT / "q2_widths.csv", index=False)
    wr = widths[widths["mode"] == "joint"].set_index("case").median_ratio
    d = paired.query("param == 'q2' and variant == 'joint' and control == 'base'").iloc[0]
    unresolved = []
    for name in missing:
        for f, trial in attempts(name):
            worst = int(np.argmax(trial["rhat"]))
            unresolved.append([name, f.stem, f"{trial['rhat'][worst]:.4f}",
                               NAMES[worst], f"{min(trial['ess']):.0f}"])
    mixing_note = (table(["未计分盲例", "采样尝试", "最大 R̂", "对应参数", "最小 ESS"], unresolved)
                   if unresolved else "")
    sw = joint.groupby(["case", "mode"]).sw.median().unstack()
    improved = int((sw.joint < sw.base).sum())
    tails = intervals.query("param == 'depth_sd'").groupby(["case", "mode"]).p975.median().unstack()
    sdref = mcmc.query("param == 'depth_sd'").set_index("case").p975
    closer = int((abs(tails.joint - sdref) < abs(tails.base - sdref)).sum())
    gate = totals.loc["joint"]
    ref_tail = predictive[predictive["mode"] == "MCMC"]
    joint_tail = predictive[predictive["mode"] == "joint"]
    geometry_notes = []
    for name, label in (("near1", "近擦边 1"), ("near2", "近擦边 2"),
                        ("lower1", "低密度边界"), ("normal1", "普通对照")):
        if name in sw.index:
            geometry_notes.append(f"{label}为 {sw.loc[name,'base']:.2f} → {sw.loc[name,'joint']:.2f}")
    REPORT.write_text(f"""# KOI-97.01 擦边凌星的联合后验盲测

在 {len(names)} 个通过参考链诊断的盲例中，两项修正合用使 {improved} 例的九维后验距离中位数低于基准，{closer} 例的事件深度离散度上尾更接近 MCMC。基准通过 {totals.loc['base','sum']}/{totals.loc['base','size']} 组预设联合判据，合用修正后通过 {gate['sum']}/{gate['size']} 组。每个盲例的两个架构和两份训练集共享参考链，这些分数不能视作独立成功率。[冻结配置](../results/koi97_ridge/freeze.json)

## 开发例中的概率质量

在上一轮已披露的短窗口擦边例，每个方法抽取 512 个样本。根据有限曝光 batman 曲线计算半深全宽与进出凌星 10%–90% 过渡时间的平均值，再选择两个指标均在 MCMC 第 10–90 百分位内的样本。MCMC、MDN、NSF 分别有 {bd.loc['MCMC','n']}、{bd.loc['MDN','n']}、{bd.loc['NSF','n']} 个样本入带。在这个相近的形状范围内，q₂ 中位数分别为 {bd.loc['MCMC','q2']:.3f}、{bd.loc['MDN','q2']:.3f}、{bd.loc['NSF','q2']:.3f}，精确 R1 对数似然中位数分别为 {bd.loc['MCMC','ll']:.1f}、{bd.loc['MDN','ll']:.1f}、{bd.loc['NSF','ll']:.1f}。MDN 入带样本很少，条件估计的精度较低。[开发例抽样](../results/koi97_ridge/development.csv)

## 受控改动与盲测

所有方法使用 P2 先验、±0.34 天的 R1 观测窗口和同一三起点最低 χ² 拟合。针对 P2 的轨道几何与曝光保守界为 {cfg['certificate_days']:.6f} 天。采用与 67-KOI 发布版逐列核对过的 KOI-97.01 时间采样及误差，共 98 个 SC 事件。实验使用高斯事件模型产生的模拟光变。[发布版核验](../data/catalog/release67/README.md)

- **base** 沿用形状优先的有界变换和既有的深度离散度累积分布函数（CDF）。
- **ridge** 首先对 q₂ 做 logit 变换，剩余形状坐标使用给定 q₂ 后的局部 Fisher 协方差尺度。用 QR 分解重排原有因子，保留 asinh 尾部变换、偏心率约束和物理 Jacobian。
- **joint** 在 ridge 上更换 ln(s_d) 的坐标尺度。从拟合光变、98 个事件投影、测量方差与基线协方差构造 CDF，积分消去共同偏移，保留 2% 均匀混合。CDF 仅用于可逆变换。所有网络均使用相同的 224 个输入特征；参考似然使用完整的 R1 联合协方差。

独立训练集两份，每份 2,048 例；优化器种子 17291。验证集 192 例，无筛选新盲测集另有 192 例。另生成 2 个擦边、2 个近擦边、1 个低密度边界和 1 个普通压力测试例。以 1−b−r 衡量与擦边的距离，取负为擦边，0 至 0.025 为本轮近擦边。筛选依据在模拟前冻结。各方法按相同预算配对，开展单目标机制检验；与旧 8,160 例实验的差值混合了训练预算、窗口及先验变化。[压力测试几何与模拟真值](../results/koi97_ridge/stress_cases.csv)

## 与精确 R1 参考比较

{table(["盲例","基准 SW","q₂ 修正 SW","两项修正 SW","分链 SW","四维 SW 基准 → 两项","四维分链 SW","q₂ 四分位最大质量误差（百分点）基准 → 两项"],joint_rows)}

基准至两项修正的联合距离随几何条件变化：{'，'.join(geometry_notes)}。比较同一个例的不同方法可以消除该例的噪声抽样差异，每种几何条件只有一至两个独立案例。

两个严格擦边例恰好也靠近密度先验的两端。grazing1、grazing2 的真实 log₁₀ρ 分别为 {np.log10(density_truth['grazing1']):.3f}、{np.log10(density_truth['grazing2']):.3f}，P2 范围为 [2.1, 3.4]。near2 的值为 {np.log10(density_truth['near2']):.3f}。这种共同出现限制了对误差来源的归因。下一批有区分力的对照应同时包含密度位于先验内部和靠近边界的擦边例，并匹配凌星信噪比。

q₂ 的区间宽度也随几何而变。以各例 MCMC 的 68% 区间宽度为 1，两项修正后四个网络配置的宽度比中位数为 {', '.join(f'{n} {wr[n]:.2f}' for n in names)}。这个诊断可以识别同一变换在某些光变上给出过窄区间、在其他光变上给出过宽区间的情况。[逐例宽度比](../results/koi97_ridge/q2_widths.csv)

九维距离使用白化物理坐标，密度和深度离散度取对数。四维单独对白化后的 (b, ln r, q₂, ln s_d) 比较。表内为两种架构、两份训练集的中位数，距离越小越好。预设达标要求九维 sliced Wasserstein 距离 ≤ 分链底噪 + 0.20，同时密度和 b 中位数的绝对偏差均 ≤0.30 个参考 68% 半宽。四条链须达到最大 R̂ ≤1.01、最小 ESS ≥400；入选链的最差值为 {selected.max_rhat.max():.4f} 和 {selected.min_ess.min():.0f}。缺少达标参考链的案例为 {', '.join(missing) or '无'}。[全部采样尝试](../results/koi97_ridge/convergence.csv) · [逐模型距离、质量偏差与蒙特卡洛离散度](../results/koi97_ridge/joint.csv)

{table(["盲例","MCMC 入形状带比例","入带比例 基准 → 两项","入带 MCMC q₂","入带 q₂ 基准 → 两项"],contact_rows)}

各盲例独立使用其参考形状带，供诊断使用。每种方法每例抽取 256 个样本，入带数与条件似然见数据表。Corner 图显示第一份训练集的 NSF 与 MCMC；金色标记为模拟真值，实线与点线分别圈出 68% 与 95% 的概率质量。[条件诊断](../results/koi97_ridge/contact_conditioned.csv) · {links}

**事件深度离散度的 97.5 百分位，单位为凌星深度的百分比。** 参考列为 MCMC，其余列为四个网络配置的中位数。

{table(["盲例","匹配 MCMC","基准","q₂ 修正","两项修正"],tail_rows)}

[完整参考分位数](../results/koi97_ridge/mcmc_intervals.csv) · [逐模型分位数](../results/koi97_ridge/intervals.csv)

每种方法每个盲例另抽取 24 个后验样本，模拟同一 R1 观测，检查折叠箱与事件投影的标准化平方残差。折叠箱上重复观测统计量超过实际模拟观测的比例，参考链为 {ref_tail.fold_tail.min():.2f}–{ref_tail.fold_tail.max():.2f}，两项修正合用的网络为 {joint_tail.fold_tail.min():.2f}–{joint_tail.fold_tail.max():.2f}。每项仅 24 次复制，适合发现较大的形状偏差。[两组后验预测检验](../results/koi97_ridge/predictive.csv)

另核验入选参考样本的物理支持。传输提议会尝试 e≥1 的轨道，在拒绝之前计算轨道坐标时产生平方根警告；保留的参考样本全部通过有限值、密度范围及近星点几何检查。各达标采样尝试中，单链中位数与该例最终参考中位数的最大差异为 {max_chain_shift:.2f} 个参考 68% 半宽（遍历九个参数）。部分擦边参考的初始采样未达标，后续尝试仅更换提议分布或增加步数，保留精确似然、先验和收敛要求。[链间稳定性](../results/koi97_ridge/chain_stability.csv)

{mixing_note}

## 无筛选覆盖率与成本

{table(["架构","设置","九维 SW 中位数","达标/比较数","ρ 68% 覆盖","q₂ 68% 覆盖","s_d 68% 覆盖","s_d 真值高于 97.5 百分位","物理坐标测试 NLL"],rows)}

命中率在两份训练集之间取均值，每份使用相同的 192 条独立光变。以光变为重抽样单位，合用修正与基准的 q₂ 覆盖差为 {100*d.difference:+.1f} 个百分点（配对 bootstrap 95% 区间 {100*d.lo:+.1f} 至 {100*d.hi:+.1f}）。上侧未覆盖率的标称值为 2.5%。每个配置分别保存 Wilson 区间、SBC 秩统计、擦边子组结果。独立训练实现仅两份；按真值条件筛选的子组覆盖率可偏离标称水平。盲测共检出 {int(q2.invalid.sum())} 个超出数值容差支持的样本。[校准表](../results/koi97_ridge/calibration.csv) · [配对覆盖差](../results/koi97_ridge/paired_coverage.csv)

![联合距离与盲测 SBC](../results/koi97_ridge/ridge_validation.png)

两份训练集的模拟与特征构建分片合计 {prep:.1f} 秒；12 次训练合计 {train:.1f} 秒。每条盲测光变抽取和解码 512 个样本平均 {q2.seconds.mean():.4f} 秒，含摊分的模型加载时间。参考采样各次记录的耗时合计 {refs.seconds.sum():.0f} 秒，未计提议坐标的前置构建。并行任务共享 CPU。这里只测量了一个目标的一种观测配置。

## 下一步

{decision(joint, names)}

本轮对照均使用模拟数据。真实 Kepler 时间相关噪声和上游筛选效应仍待单独验证，未更新 KOI-97.01 的实测密度结论。[复现命令](../scripts/run_koi97_ridge.sh) · [模拟、检查点和后验样本](../results/koi97_ridge/) · [测试记录](../results/koi97_ridge/tests.txt)
""")


def decision(joint, names):
    failed = joint[(joint["mode"] == "joint") & ~joint.gate]
    if len(failed):
        counts = failed.groupby("case").size()
        return (f"**NO-GO，暂缓十参数及跨目标扩展。** 两项修正合用后，仍有 {len(counts)}/{len(names)} "
                "个压力例至少一组配置偏离匹配参考。先在已解盲的失败例上检验网络提议对高似然退化带的覆盖："
                "用精确 R1 对数似然和原先验对提议做重要性加权，报告权重有效样本量、最大权重与重复抽样稳定性。"
                "若有效质量集中在极少样本上，优先改善提议覆盖；若权重稳定，再用新盲例验证修正后的联合距离。")
    return ("**CONDITIONAL GO，仅扩大单目标盲测。** 当前配置通过这批联合判据，"
            "需要独立复现压力案例和真实噪声下的表现，再评估跨目标扩展。")


if __name__ == "__main__":
    report()

