"""Report the frozen R1 density-box sensitivity experiment in physical units."""

import json
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter
import numpy as np
import pandas as pd

from koi97_density_scan import OUT
from koi97_density_metrics import SW_EXCESS, DENSITY_SHIFT


def main():
    data = pd.read_csv(OUT / "masses.csv")
    metrics = pd.read_csv(OUT / "network_errors.csv")
    summary = (
        metrics.groupby(["case", "arch"])
        .agg(
            sw=("sw", "median"),
            sw_min=("sw", "min"),
            sw_max=("sw", "max"),
            excess=("excess_sw", "median"),
            rho_shift=("rho_shift", "median"),
            sw_mc=("sw_mc_sd", "median"),
        )
        .reset_index()
        .merge(data, on="case")
    )
    summary["mass"] = np.where(
        summary.side == "upper", summary.upper_mass, summary.lower_mass
    )
    summary["flag"] = summary.excess > SW_EXCESS
    summary["rho_flag"] = summary.rho_shift.abs() > DENSITY_SHIFT
    summary.to_csv(OUT / "by_case_arch.csv", index=False)
    fresh = summary.query('side!="real"').copy()
    fig, axes = plt.subplots(
        3, 2, figsize=(10, 8.7), sharex=True, sharey="row", layout="constrained"
    )
    groups = []
    association = []
    for col, side in enumerate(("lower", "upper")):
        for arch, color, marker in (("MDN", "#9c4c27", "o"), ("NSF", "#196c80", "s")):
            d = fresh[(fresh.side == side) & (fresh.arch == arch)].sort_values("mass")
            x = 100 * d.mass.to_numpy()
            y = d.sw.to_numpy()
            lo = 100 * d[side + "_lo"].to_numpy()
            hi = 100 * d[side + "_hi"].to_numpy()
            axes[0, col].errorbar(
                x,
                y,
                xerr=[np.maximum(0, x - lo), np.maximum(0, hi - x)],
                yerr=[y - d.sw_min, d.sw_max - y],
                fmt=marker,
                color=color,
                alpha=0.75,
                ms=4,
                capsize=2,
                lw=0.8,
                label=arch,
            )
            axes[1, col].scatter(
                x, d.rho_shift.abs(), c=color, marker=marker, s=23, alpha=0.75
            )
            axes[0, col].scatter(
                x,
                d.split_sw,
                c=".45",
                marker="_",
                s=35,
                label="MCMC split" if arch == "MDN" else None,
            )
            a = d.mass.to_numpy()
            e = d.excess.to_numpy()
            rank = lambda x, y: np.corrcoef(pd.Series(x).rank(), pd.Series(y).rank())[
                0, 1
            ]
            rng = np.random.default_rng(45713)
            bootstrap = []
            for i in range(1500):
                idx = rng.integers(len(d), size=len(d))
                if np.ptp(a[idx]) and np.ptp(e[idx]):
                    bootstrap.append(rank(a[idx], e[idx]))
            estimates = np.quantile(bootstrap, [0.025, 0.975])
            association.append(
                dict(
                    side=side,
                    arch=arch,
                    n=len(d),
                    spearman=rank(a, e),
                    lo=estimates[0],
                    hi=estimates[1],
                    min_mass=d.mass.min(),
                    max_mass=d.mass.max(),
                    sw_flags=int(d.flag.sum()),
                    rho_flags=int(d.rho_flag.sum()),
                )
            )
            for label, l, h in (
                ("<5%", 0, 0.05),
                ("5–25%", 0.05, 0.25),
                ("≥25%", 0.25, 1.01),
            ):
                g = d[(d.mass >= l) & (d.mass < h)]
                groups.append(
                    dict(
                        side=side,
                        arch=arch,
                        band=label,
                        n=len(g),
                        sw=g.sw.median(),
                        floor=g.split_sw.median(),
                        excess=g.excess.median(),
                        flags=g.flag.sum(),
                        rho_flags=g.rho_flag.sum(),
                    )
                )
        side_data = data[data.side == side]
        cut_shift = (side_data.nested_density50 - side_data.wide_density50).abs() / (
            (side_data.wide_density84 - side_data.wide_density16) / 2
        )
        axes[2, col].scatter(
            100 * side_data[side + "_mass"],
            cut_shift,
            marker="o",
            color="#374a57",
            s=22,
        )
        axes[2, col].axhline(DENSITY_SHIFT, color=".45", ls="--", lw=1)
        for ax in axes[:, col]:
            ticks = [0, 0.5, 1, 5, 25, 100]
            ax.set_xscale("symlog", linthresh=1)
            ax.xaxis.set_major_locator(FixedLocator(ticks))
            ax.xaxis.set_major_formatter(
                FixedFormatter(["0", "0.5", "1", "5", "25", "100"])
            )
            ax.set_xlim(-0.2, 110)
            ax.grid(alpha=0.18)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0, col].set_title(side.capitalize() + " density boundary")
        axes[0, col].set_yscale("log")
        axes[1, col].axhline(DENSITY_SHIFT, color=".45", ls="--", lw=1)
        axes[2, col].set_xlabel("Broad-posterior mass outside old bound (%)")
    axes[2, 0].set_ylabel("MCMC shift from prior cut\n(wide 68% half-widths)")
    axes[0, 0].set_ylabel("9D sliced Wasserstein distance")
    axes[1, 0].set_ylabel("Absolute density median shift\n(old MCMC 68% half-widths)")
    axes[0, 0].legend(frameon=False)
    fig.savefig(OUT / "mass_vs_error.png", dpi=180)
    fig.savefig(OUT / "mass_vs_error.pdf")
    plt.close(fig)
    gs = pd.DataFrame(groups)
    cs = pd.DataFrame(association)
    gs.to_csv(OUT / "groups.csv", index=False)
    cs.to_csv(OUT / "association.csv", index=False)
    r = data.query('side=="real"').iloc[0]
    real_rb = json.loads((OUT / "real_conditional_tails.json").read_text())
    bridge = json.loads((OUT / "real_bridge.json").read_text())
    byside = []
    for side in ("lower", "upper"):
        d = data.query("side==@side")
        byside.append(
            f"| {side} | {len(d)} | {100 * d[side + '_mass'].min():.2f}–{100 * d[side + '_mass'].max():.2f}% |"
        )
    bygroup = []
    for t in gs.itertuples():
        if t.n:
            bygroup.append(
                f"| {t.side} | {t.arch} | {t.band} | {t.n} | {t.sw:.3f} | {t.floor:.3f} | {t.flags}/{t.n} | {t.rho_flags}/{t.n} |"
            )
    byassoc = [
        f"| {v.side} | {v.arch} | {v.spearman:+.2f} [{v.lo:+.2f}, {v.hi:+.2f}] |"
        for v in cs.itertuples()
    ]
    verified = data[data.wide_pass & data.old_pass]
    direct = data[~data.old_ref.str.contains("within")]
    link = "../results/koi97_density_scan/"
    b = data.loc[data.outer_mass.idxmax()]
    sensitivity = []
    for side in ("lower", "upper"):
        d = data.query("side==@side").copy()
        d["delta"] = (d.nested_density50 - d.wide_density50).abs() / (
            (d.wide_density84 - d.wide_density16) / 2
        )
        d["mass"] = d[side + "_mass"]
        large = d[d.delta > 0.30].sort_values("mass")
        small = d[d.delta <= 0.30].sort_values("mass")
        if len(large) and len(small):
            sensitivity.append(
                f"| {side} | {len(large)}/{len(d)} | {100 * large.mass.iloc[0]:.1f}% ({large.case.iloc[0]}) | {100 * small.mass.iloc[-1]:.1f}% ({small.case.iloc[-1]}) |"
            )
    threshold = []
    for (side, arch), d in fresh.groupby(["side", "arch"]):
        flagged = d[d.flag].sort_values("mass")
        clear = d[~d.flag].sort_values("mass")

        def describe(v):
            return f"{100 * v.mass:.2f}% ({v.case})"

        threshold.append(
            f"| {side} | {arch} | {describe(flagged.iloc[0]) if len(flagged) else '无'} | {describe(clear.iloc[-1]) if len(clear) else '无'} |"
        )
    report = f"""# KOI-97.01 的密度先验边界敏感性

固定 R1 和全部非密度先验，使用在物理对数密度上均匀的三个嵌套区间。旧区间为 [2.1,3.4]，中等宽度为 [1.8,3.7]，最宽为 [1.5,4.0]，单位基于 kg/m³。**截断质量衡量换先验对真实贝叶斯目标的影响；九维联合距离衡量在原先验下神经网络的近似误差。**

## 真实观测

在 {r.wide_ref} 中，低于旧下界的抽样有 {int(r.lower_hits)} 个，高于旧上界的有 {int(r.upper_hits)} 个（4 条链，密度 ESS {r.rho_ess:.0f}）。沿单个偏心率坐标做条件积分曾给出 {real_rb["lower"]:.2g} 的下尾估计，四条外层链的均值跨多个数量级，显示其他坐标固定后罕见联合区域采样不足。该估计仅作为失败诊断保留。

进一步对相同 R1 宽后验加入已知的指数倾斜权重 exp[t(logρ−2.37)]，用四条独立链采样每个偏置分布。t 取 −120、−90、−60、−30、0、30。相邻系综用双向 Bennett 比值估计归一化常数，混合重要性重加权回 t=0。相邻重叠系数最低为 {min(bridge["adjacent_overlap"]):.3f}。**下尾概率为 {bridge["lower"]:.3g}**，64 步分块 bootstrap 的 95% 蒙特卡洛区间为 [{bridge["lower_mc95"][0]:.3g}, {bridge["lower_mc95"][1]:.3g}]。上尾给出保守的量级约束：利用 t=30 时的归一化常数和 Markov 不等式，所得上界估计为 **{bridge["upper_chernoff"]:.3g}**，上界自身的 95% MC 区间为 [{bridge["upper_bound_mc95"][0]:.3g}, {bridge["upper_bound_mc95"][1]:.3g}]。偏置分布仅用于访问罕见区域，再重加权回目标分布，报告的尾概率对应原定义的宽后验。区间反映有限采样，不包含真实星光噪声模型的不确定性。[稀有尾部与各倾斜链诊断]({link}real_bridge.json)

| 真实数据 R1 MCMC | 密度中位数 [16%,84%] kg/m³ |
|---|---|
| 最宽先验 | {r.wide_density50:.1f} [{r.wide_density16:.1f}, {r.wide_density84:.1f}] |
| 原先验，独立既有链 | {r.old_density50:.1f} [{r.old_density16:.1f}, {r.old_density84:.1f}] |

## 新模拟与比较方式

以冻结种子生成 24 条独立光变，每个边界 12 条。在原训练先验内抽取参数，以注入的表观对数密度到相应物理边界的有向距离分六档，每档两次重复。负值表示表观密度越过物理界。这是压力测试，入选标签不进入推断，频率不代表 Kepler 总体。两种修正后架构各用三个冻结训练种子和共同的新观测，每个网络每例抽取 4096 个样本。网络只与原先验 MCMC 比较。网络抽样也用于参考链提议初始化，生产步经过精确似然 MH 校正。[预设观测设计和校验和]({link}design.json)

最宽 MCMC 保留 R1 固定时刻、98 个事件、噪声、基线条件和折叠–事件交叉协方差。固定同一似然并只改变均匀对数密度区间，旧后验正好等于最宽后验限制在旧区间后重新归一化。两者联合总变差距离恰等于被截掉的总质量。宽链回访旧区间构成原先验的 matched MCMC；四条链取等长轨迹检查收敛。对入选的极端案例、交叉核查案例和未通过诊断的条件轨迹，使用独立原先验链。{len(verified)}/{len(data)} 个对象的宽、窄参考均达 split/folded R̂ ≤1.01 且所有物理参数 ESS ≥400。直接窄链共 {len(direct)} 个（含真实目标）。直接链与条件轨迹的比较见逐例表；有效条件样本很少时以直接参考为准。[质量、密度与诊断]({link}masses.csv)

| 分组 | 新案例数 | 对应边界外的宽后验质量范围 |
|---|---:|---:|
{chr(10).join(byside)}

设宽后验落在旧下、上界外的概率为 L 和 U。旧先验下密度的第 q 分位，对应宽先验下的 L + q(1−L−U) 分位。比如仅单侧截掉 10% 时，中位数会沿宽后验的分位轴移动 5 个百分点。以下用密度的实际位移衡量科学影响：把原先验与宽先验的中位数差除以宽后验的 68% 半宽。

| 边界 | 位移 >0.30 半宽 | 首个超过的实测质量 | 仍未超过的最大实测质量 |
|---|---:|---|---|
{chr(10).join(sensitivity)}

宽链再条件化到中等宽度，以检查最宽选择。所有案例中落在中等区间外的最大实测比例为 {b.outer_mass:.3g}。实际宽链访问的表观对数密度范围 [{data.apparent_min.min():.3f},{data.apparent_max.max():.3f}]，内置数值范围是 [1.4,4.1]。按每链每 24 步抽样，在 ±0.17 天处最大模型通量亏损为 {data.max_grid_edge_ppm.max():.2f} ppm，在基线校准窗口边缘 ±0.20 天为 {data.max_oot_edge_ppm.max():.2f} ppm。此检查针对本次后验区域。每个案例的边界质量区间采用指示函数的自相关和分批方差估计。当计数为零，CSV 中的上分辨率用密度 ESS 近似，是经验量，极端尾部的混合时间无法从零计数估计。[逐步放宽区间的密度分位数]({link}box_scan.csv)

## 两侧的联合误差

![两侧尾部质量和联合误差]({link}mass_vs_error.png)

上排是同案例 MCMC 白化坐标下 64 个方向的 sliced Wasserstein 距离。灰线段是独立链间距离，竖误差条为三个种子范围，横条为截断质量的 MC 不确定度或零计数分辨率。中排给出相对于原先验 MCMC 的神经密度中位数绝对偏差，以其 68% 半宽为单位。下排单独显示旧先验截断本身造成的密度中位数偏移，单位为宽后验的 68% 半宽。表中先按同一案例的三个种子取中位数。为了描述误差大小，用 SW 超出分链底噪 0.20 和绝对密度偏移超过 0.30 个半宽作为两个操作性标记，它们不定义普适可靠性标准。

| 边界 | 网络 | 截断质量 | 案例数 | SW 中位数 | 分链底噪 | 联合误差标记 | 密度偏移标记 |
|---|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(bygroup)}

| 边界 | 网络 | 截断质量与超额 SW 的 Spearman 相关 [案例 bootstrap 95% 区间] |
|---|---|---|
{chr(10).join(byassoc)}

| 边界 | 架构 | 首个触发联合误差标记的实测质量 | 仍未触发的最大实测质量 |
|---|---|---|---|
{chr(10).join(threshold)}

这些是不同模拟光变上的离散观测点；如果两列质量重叠，则该组结果不能用单个截断质量阈值划分。

从贝叶斯目标本身看，截掉 5% 质量即表示 0.05 的联合总变差，截掉 25% 则为 0.25。这一关系在两侧相同。对神经误差，单侧只有 12 个案例，各案例的临边昏暗、几何、深度离散度、信噪比也在变化。相关性和分档标记只描述本组样本，不足以给出对下一条光变有保证的单个百分比。区间采用案例为抽样单位并固定本次设计，三个种子共享训练集。此处理集中于模拟器内误差；真实噪声与模型失配单独评估。[每例每种子的联合与退化指标]({link}network_errors.csv)

## 结论与后续检验

真实目标的两侧边界质量都太小，无法解释现有密度不确定度。在下边界，超过 25% 的截断质量可视作本组案例中需要额外 matched MCMC 核验的信号。在上边界，upper1a 虽截掉约 89%，两种冻结网络相对于原先验 MCMC 的 SW 仍分别只有约 0.26、0.19；upper6b 则在零次上尾命中时分别达到约 1.85、1.03。后者六个网络的最大单参数中位数偏差均来自事件深度离散度。若继续定位误差，优先在相同几何条件和事件离散度下做配对模拟，分别改变边界距离和离散度。本报告的相关性不能代替这种因果检验。

## 复现

在项目目录用既有环境运行 `sh scripts/run_koi97_density_scan.sh`。参考采样、样本、后验分位数、图和数值表分别保存在 [实验目录]({link})，冻结模型和历次数据为只读输入。
"""
    (OUT.parent.parent / "reports/koi97_density_prior_sensitivity.md").write_text(
        report
    )


if __name__ == "__main__":
    main()
