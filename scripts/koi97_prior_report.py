"""Summarise fixed-prior R1 sensitivity, calibration, references and observation limits."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from koi97_prior_audit import OUT, SETTINGS, ARCHS
from koi97_prior_audit import design
from koi97_prior_evaluate import load_reference
from koi97_expanded import physical_samples
from koi97_bench_corners import corner


def table(header, rows):
    return "\n".join(
        ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        + ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    )


def main():
    joint = pd.read_csv(OUT / "joint.csv")
    quant = pd.read_csv(OUT / "intervals.csv")
    ref = pd.read_csv(OUT / "references.csv")
    info = pd.read_csv(OUT / "information.csv")
    support = (
        pd.read_csv(OUT / "design_support.csv")
        .query("split=='test'")
        .set_index("setting")
    )
    numerical = pd.read_csv(OUT / "prior_support.csv").set_index("setting")
    cal = pd.concat(
        [pd.read_csv(OUT / k / "calibration.csv") for k in SETTINGS], ignore_index=True
    )
    cal.to_csv(OUT / "calibration.csv", index=False)
    audit = pd.read_csv(OUT / "pilot_box_audit.csv")
    outside = audit.filter(like="_outside")
    real = quant.query(
        "case=='real' and method=='MCMC' and param=='rho_kg_m3'"
    ).set_index("setting")
    exp_rows = []
    for key in SETTINGS:
        a = real.loc[key]
        w = info.query("setting==@key").set_index("param")
        exp_rows.append(
            [
                key,
                f"{a.p50:.1f} [{a.p16:.1f}, {a.p84:.1f}]",
                f"{50 * (a.p84 - a.p16) / a.p50:.1f}%",
                *(
                    f"{w.loc[k, 'width_ratio']:.3f}"
                    for k in ("logrho", "logrho_app", "k")
                ),
            ]
        )
    jointrows = []
    pairs = joint.pivot(
        index=["setting", "case", "arch"], columns="coords", values="sw"
    ).reset_index()
    for (key, name), d in pairs.groupby(["setting", "case"], sort=False):
        d = d.set_index("arch")
        floor = ref[(ref.setting == key) & (ref.case == name)].floor.iloc[0]
        jointrows.append(
            [
                key,
                name,
                *[
                    f"{d.loc[a, 'original']:.2f} → {d.loc[a, 'corrected']:.2f}"
                    for a in ARCHS
                ],
                f"{floor:.2f}",
            ]
        )
    calib = []
    for key in SETTINGS:
        for arch in ARCHS:
            d = cal.query("setting==@key and arch==@arch")

            def perc(param):
                g = d[d.param == param].set_index("coords")
                return f"{g.loc['original', 'cover68'] * 100:.1f} → {g.loc['corrected', 'cover68'] * 100:.1f}"

            c = d.query("coords=='corrected' and param=='rho_kg_m3'").iloc[0]
            calib.append(
                [
                    key,
                    arch,
                    perc("rho_kg_m3"),
                    perc("q2"),
                    perc("depth_sd"),
                    f"{100 * c.lo68:.1f}–{100 * c.hi68:.1f}",
                    f"{100 * c.cover95:.1f}",
                ]
            )
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), layout="constrained")
    pos = np.arange(len(SETTINGS))
    r = real.loc[list(SETTINGS)]
    axes[0].errorbar(
        pos,
        r.p50,
        yerr=[r.p50 - r.p16, r.p84 - r.p50],
        fmt="o",
        capsize=4,
        color="#243848",
    )
    axes[0].set_ylabel("Real R1 density (kg m⁻³)")
    for arch, offset, color in (("MDN", -0.08, "#a9512d"), ("NSF", 0.08, "#216f84")):
        g = (
            cal.query("arch==@arch and coords=='corrected' and param=='rho_kg_m3'")
            .set_index("setting")
            .loc[list(SETTINGS)]
        )
        axes[1].errorbar(
            pos + offset,
            100 * g.cover68,
            yerr=[100 * (g.cover68 - g.lo68), 100 * (g.hi68 - g.cover68)],
            fmt="o",
            capsize=3,
            color=color,
            label=arch,
        )
        for case, marker in (
            ("lower", "v"),
            ("upper", "^"),
            ("lower1a", "s"),
            ("upper1a", "D"),
        ):
            selected = pairs.query("setting=='P1' and arch==@arch and case==@case")
            if selected.empty:
                continue
            d = selected.iloc[0]
            axes[2].plot(
                [0, 1],
                [d.original, d.corrected],
                color=color,
                alpha=0.65,
                marker=marker,
            )
    for ax in axes[:2]:
        ax.set_xticks(pos, list(SETTINGS), rotation=25)
    axes[1].axhline(68, ls="--", lw=1, color=".4")
    axes[1].set_ylabel("Density 68% coverage (%)")
    axes[1].legend(frameon=False)
    axes[2].set_xticks([0, 1], ["Orbit first", "Shape first"])
    axes[2].set_ylabel("P1 joint sliced Wasserstein")
    axes[2].set_yscale("log")
    axes[2].set_xlim(-0.2, 1.2)
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "prior_audit.png", dpi=175)
    plt.close(fig)
    row = design("P0").row
    overlays = {}
    colors = {
        "0.5x eclipse error": "#377e84",
        "Measured error": "#252525",
        "1.5x eclipse error": "#b55c31",
    }
    for key, label in zip(("P3tight", "P0", "P3weak"), colors):
        chain, _ = load_reference(key, "real")
        overlays[label] = physical_samples(row, chain.reshape(-1, 9))
    fig = corner(
        overlays,
        None,
        [6, 0, 5, 7],
        "Kepler-7 b  ·  eclipse constraint sensitivity",
        colors,
    )
    fig.savefig(OUT / "real_orbit_corner.png", dpi=170)
    plt.close(fig)
    from scipy.optimize import least_squares

    s = design("P2")
    y = np.load(OUT / "P2/grazing.npz")["y"]
    c = s.embed(y)[0]
    lower = [*s.fit_box[0], 0.0001, 0.0001, -900]
    upper = [*s.fit_box[1], 1.15, 1.18, 900]

    def residual(x):
        return (s.fast_curve(x) - y[: s.nb]) / s.err

    fits = []
    for start_b in (0.52, 0.80, 0.90, 0.95, 0.97):
        fit = least_squares(
            residual,
            [2.65, start_b, 0.085, 0.4, 0.36, 0],
            bounds=(lower, upper),
            x_scale=[0.3, 0.25, 0.02, 0.3, 0.3, 100],
            max_nfev=90,
            ftol=1e-6,
        )
        fits.append(
            dict(
                start_b=start_b,
                chi2=2 * fit.cost,
                b=fit.x[1],
                q2=fit.x[4],
                logrho_app=fit.x[0],
                success=fit.success,
            )
        )
    fits = pd.DataFrame(fits)
    fits.to_csv(OUT / "grazing_embedding.csv", index=False)
    best_fit = fits.loc[fits.chi2.idxmin()]
    ranks = pd.read_csv(OUT / "P2/ranks.csv.gz")
    v = np.load(OUT / "P2/test.npz")["v"]
    ranks["grazing"] = (v[:, 1] > 1 - v[:, 2])[ranks["case"].to_numpy()]
    geometry = ranks.groupby(["arch", "coords", "grazing", "param"]).agg(
        n=("c68", "size"), covered68=("c68", "sum"), covered95=("c95", "sum")
    )
    geometry.to_csv(OUT / "P2/geometry_coverage.csv")
    grazing_hits = [
        int(geometry.loc[(a, "corrected", True, "rho_kg_m3"), "covered68"])
        for a in ARCHS
    ]
    stress_figures = []
    for key, name in (("P1", "lower"), ("P1", "upper"), ("P2", "grazing")):
        chain, _ = load_reference(key, name)
        if chain is None:
            continue
        s = design(key)
        samples = {"MCMC": physical_samples(s.row, chain.reshape(-1, 9))}
        with np.load(OUT / key / f"{name}_neural.npz") as d:
            for arch in ARCHS:
                arr = next(k for k in d.files if k.startswith(arch + "_corrected_"))
                samples[arch] = physical_samples(s.row, d[arr])
        with np.load(OUT / key / f"{name}.npz") as d:
            truth = physical_samples(s.row, d["v"].reshape(1, 9))[0]
        indices = [0, 1, 2, 4] if key == "P2" else [6, 0, 5, 7]
        fig = corner(
            samples,
            truth,
            indices,
            f"{key} {name}  ·  matched posterior",
            density_log_bounds=s.raw.transit.density_bounds,
        )
        filename = f"{key}_{name}_corner.png"
        fig.savefig(OUT / filename, dpi=145)
        plt.close(fig)
        stress_figures.append(
            f"[{key} {name}](../results/koi97_prior_audit/{filename})"
        )
    q = pairs.query("setting=='P1' and case in ['lower','upper']")
    n_win = int((q.corrected < q.original).sum())
    weak = real.loc["P3weak"]
    tight = real.loc["P3tight"]
    ratio = (weak.p84 - weak.p16) / (tight.p84 - tight.p16)
    tested = cal.query("param=='rho_kg_m3'")
    rounded = tested.query(
        "setting=='P2' and arch=='MDN' and coords=='corrected'"
    ).rounded_edges.iloc[0]
    from koi97_prior_audit import case_names

    missing = [
        f"{key}/{name}"
        for key in SETTINGS
        for name in case_names(key)
        if not ((ref.setting == key) & (ref.case == name)).any()
    ]
    sub = joint.query(
        "setting=='P1' and coords=='corrected' and case in ['lower','upper']"
    )
    loc = sub.loc[sub.sw.idxmax()]
    link = "../results/koi97_prior_audit/"
    report = f"""# KOI-97.01 的先验敏感性与跨宿主设计

**真实观测中，次食误差尺度从 0.5× 增至 1.5× 后，恒星密度的中央 68% 区间宽度增加为 {ratio:.2f} 倍。** 在 P1 自身的新密度边界，形状优先坐标相对轨道优先坐标在 {n_win}/{len(q)} 个有合格参考的架构–案例组合中降低了联合误差。修正后偏差最大的组合是 {loc["case"]} / {loc.arch}，SW={loc.sw:.2f}，其参考分链底噪为 {loc.floor:.2f}。测试的是 KOI-97.01 的固定 R1 设计。[共享先验协议](stellar_prior_protocol.md)

## 范围、先验与观测设计

将协作者保留的 69 个 KOI 与 2017 年发表的中位数逐个按 KOI 与 KIC 匹配。单看密度、b、r，分别有 {outside.iloc[:, 0].sum()}、{outside.iloc[:, 1].sum()}、{outside.iloc[:, 2].sum()} 个发表中位数越过 pilot 区间；至少一项越界的有 **{outside.any(axis=1).sum()}/69 个 KOI，涉及 {audit[outside.any(axis=1)].kic.nunique()}/60 个宿主**。同一宿主的多颗行星会重复计数。中位数是既有凌星拟合的描述性基准，包含文献中已知的推断问题；不用于选择先验端点或训练标签。[逐目标审计]({link}pilot_box_audit.csv)

| 设置 | log₁₀ρ 的均匀范围 | b 的均匀范围 | r 的均匀范围 | 次食误差倍数 |
|---|---|---|---|---|
| P0 | [2.1,3.4] | [.15,.85] | [.055,.12] | 1 |
| P1 | [1.5,4.0] | P0 | P0 | 1 |
| P2 | P0 | [.02,.98] | [.025,.18] | 1 |
| P3tight | P0 | P0 | P0 | 0.5 |
| P3weak | P0 | P0 | P0 | 1.5 |

其余沿用 Shabram 报告的 h,k 中心、非对称测量误差及独立分量假设、固定周期和 98 个 SC 事件；q₁,q₂ 均匀、Δt₀ 均匀 ±300 秒、ln s_d 均匀 [−8,−2]。P3 的倍数同时作用在两分量两侧的误差上，原测量单位下的 ±12 标准化数值支持固定。该组是控制信息强弱的反事实实验。真实测量只对应 1× 设置。R1 的基线与深度扰动、测量噪声和折叠–事件协方差均沿用同一实现。

P0 保留已有 8,160 模拟基准，并在本轮另训等预算 P0。各臂独立按相应先验训练，**每臂 2,048 条训练、192 条验证、192 条未参与调参的测试模拟**。各臂共用随机数流以减少比较方差；因此不同臂的测试结果不应合并为独立样本。每臂训练 MDN 与 NSF 各两套坐标，共 20 个检查点。共享同一较宽的初步光变拟合范围、网络结构、优化器、验证 NLL 早停和一个训练种子。每条匹配案例每模型 4,096 个后验样本。此实验不估计跨训练种子方差。[冻结设计]({link}design.json)

## 真实 KOI-97.01 的物理敏感性

{table(["设置", "密度，kg/m³，中位数 [16%,84%]", "物理密度分数半宽", "logρ 宽度比", "logρ_app 宽度比", "k 宽度比"], exp_rows)}

[真实星体密度–偏心率与历元–偏心率的 corner plot]({link}real_orbit_corner.png) 叠加三种次食误差假设下的 matched MCMC。

宽度比为 MCMC 的 68% 宽度除以对应物理约束及次食信息已施加的先验预测参数宽度，分母使用 2,048 个训练参数的边缘分布。以 logρ 比较避免对数单位误读。值越小表明给定的光变摘要进一步集中该边缘分布。ρ_app 和 k 的差异描述持续时间约束与外部偏心率约束各自的作用。另提供以 32 个等先验概率箱估计的边缘 KL；该粗粒度统计对很窄的后验会饱和，不能当作完整联合信息增益。星震及 Gaia 没有参与拟合或先验选择。[边缘信息与辨识度]({link}information.csv)

## 原先验边界、新边界与几何

以下每行使用该设置自己的 matched MCMC。距离为同一个参考协方差白化后的九维 sliced Wasserstein，越小表示联合分布更近。箭头表示轨道优先 → 形状优先；各参考定义不同，不应把跨先验的 SW 直接当作相同物理尺度。typical 是预先固定的无筛选测试第 0 例。lower/upper 是该先验边界内 0.04 dex、且表观密度越界的首个独立抽样；grazing 满足 b>1−r。作为补充，对 P0 和 P1 都重用上一轮 lower1a / upper1a 的**同一条光变**以及两套各自匹配的既有 MCMC，便于把移动边界与更换测试光变的影响分开。

{table(["先验", "观测", "MDN SW", "NSF SW", "分链参考"], jointrows)}

所有 {len(ref)} 个对照的最大 split/folded R̂ 为 {ref.rhat.max():.4f}、最小 ESS 为 {ref.ess.min():.0f}。P0、P1 的真实和旧边界案例直接复用既有匹配链；其余采用同一 R1 精确似然校正的 MCMC。网络样本只用于新参考链的初始提议；网络训练目标始终来自模拟器。边界与擦边案例的联合后验角图：{" · ".join(stress_figures)}。两条轨道退化的相关、沿轨道四分位的质量误差、横向偏移和距离的分块 MC 误差均已保存。[联合指标]({link}joint.csv) · [逐参数区间]({link}intervals.csv) · [收敛与参考链位置]({link}references.csv)

P2 擦边例中，matched MCMC 的 b 中位数为 0.958、密度为 440 kg/m³；形状优先 MDN 与 NSF 给出 b≈0.75、0.74，密度约 1078、1097 kg/m³。共同使用的初步折叠拟合落在 b={c[1]:.3f}、q₂={c[4]:.3f}（允许超出物理范围的辅助拟合）。同一目标函数用五个固定 b 起点重算，最低 χ² 从默认起点的 {fits.iloc[0].chi2:.1f} 降至 {best_fit.chi2:.1f}，对应 b={best_fit.b:.3f}。这只诊断输入特征；修复后的神经后验仍需重新训练和盲测。[多起点拟合](../results/koi97_prior_audit/grazing_embedding.csv)

## 独立模拟的校准

困难案例另用学习到的可逆多项式提议，以及在 b、q₂ 网格上作光变拟合的提议坐标，最终均由目标先验和 R1 精确似然校正。未取得合格参考的案例：{", ".join(missing) or "无"}。未通过的链不参与后验指标。[各次参考运行及失败记录]({link}reference_attempts.csv)

各项为名义 68% 的实际覆盖百分比，轨道优先 → 形状优先。两列末值分别是修正后密度 68% 覆盖的 Wilson 95% 区间，以及名义 95% 下实际密度覆盖。每个设置在同一批测试观测上比较架构与坐标，每次抽取 512 个后验样本。逐参数保存 SBC ranks 与区间宽度。覆盖通过也可能伴随单例联合误差。

{table(["先验", "架构", "ρ 覆盖", "q₂ 覆盖", "s_d 覆盖", "ρ 覆盖 MC 区间", "ρ 在 95% 的覆盖"], calib)}

![物理敏感性、校准和边界对照]({link}prior_audit.png)

右图的三角标记为 P1 新下/上边界，方形和菱形为原边界光变。颜色与中图架构图例一致。所有测试参数的条件对数密度、覆盖率和 rank 距离见[校准表]({link}calibration.csv)。

## R1 的窗口适用范围

首次 P2 测试发现形状优先 MDN 的 98,304 个样本中有 75 个非有限值，涉及 15 条光变。浮点精度下表观密度恰好落到端点，允许的 k 区间收缩为可表示的单点。对这个极限显式求值后，用同样的模型与随机数完整重算。最终 {int(tested.invalid.sum())} 个测试样本超出数值/几何支持。但 P2 修正 MDN 中仍有 {int(rounded)} 个样本距 b 边界 ≤10⁻¹² 或距 q₁、q₂ 边界 ≤10⁻¹⁴；保留这些样本及其覆盖结果。表示和网络尾部仍有局限。

P1 的独立 192 例中，{int(support.loc["P1", "summary_wing_1ppm"])} 例在 ±0.17 天摘要边缘仍有 >1 ppm 的模型信号，{int(support.loc["P1", "oot_1ppm"])} 例在 ±0.20 天基线校准边缘也有信号，最大为 {support.loc["P1", "max_oot_ppm"]:.0f} ppm。旧 R1 把外侧数据作为连续谱，对这些长事件的条件化不再具有原先的物理保证。即使 NPE 与同一数值模型的 MCMC 一致，仍不能据此声称真实长事件的区间校准。检查只取两个窗口的两端；不重建上游选窗。P1 另有约 {100 * numerical.loc["P1", "apparent_box_rejected"]:.2f}% 的基础候选抽样因既有表观 logρ 数值范围 [1.4,4.1] 而被拒绝（独立 50,000 次）。这些条件各自在模拟与参考中一致。P2 的独立测试含 {int(support.loc["P2", "grazing"])} 次部分擦边；形状优先 MDN、NSF 的 68% 密度区间分别覆盖其中 {grazing_hits[0]}、{grazing_hits[1]} 例。该分组按真实几何条件化，不能单凭其覆盖率认定算法误差。[几何分组计数](../results/koi97_prior_audit/P2/geometry_coverage.csv) b≥1 仍超出当前持续时间变换支持。[窗口检查]({link}design_support.csv) · [数值及轨道支持审计]({link}prior_support.csv)

## 决定

**允许共享先验协议和单目标对照实验进入下一轮；暂缓十参数与跨 KOI 摊销。** 保留 P0 作数值基准。P1 应先改用随凌星持续时间变化的完整窗口或联合建模连续谱，并为新下界取得合格参考。P2 应冻结已看过的擦边例作开发样本，比较单起点与多起点预拟合输入，再用多个独立训练种子和全新的擦边光变对照 matched MCMC。比较同一份观测下联合分布的改进，并记录校准、运行成本及边界附近的数值饱和率。

保留“人为指定的密度先验边界附近的近似误差”这一术语。真实密度对 P3 的变化是物理推断对外部信息的依赖；NPE 与相应 MCMC 的差距才衡量算法误差。本轮只比较一颗恒星、一种采样设计，边界及擦边的独立案例数量有限。待窗口与擦边验证后，再比较 s_d 与 q₂ 的上尾和区间覆盖。跨 KOI 采用共享物理参照、可追溯的目标似然/类别模型、按 KIC 留出验证；通过这些检查后再扩展维度。[共同先验与外部约束协议](stellar_prior_protocol.md)

从项目根目录运行 `sh scripts/run_koi97_prior_audit.sh`。每个设置目录保存训练、验证、盲测模拟，检查点、训练曲线、SBC ranks、匹配样本或既有链引用。老模型及协作者的 FITS 均保留。[实验目录]({link})
"""
    (OUT.parents[1] / "reports/koi97_prior_audit.md").write_text(report)


if __name__ == "__main__":
    main()
