"""Render the Workstream A decision from frozen predictions and matched references."""

import pandas as pd
from koi97_workstream_a import OUT, CASES


def table(headers, rows):
    return "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "|" + "|".join(["---"] * len(headers)) + "|",
            *["| " + " | ".join(map(str, r)) + " |" for r in rows],
        ]
    )


def main():
    m = pd.read_csv(OUT / "joint_metrics.csv")
    g = pd.read_csv(OUT / "gate.csv")
    d = pd.read_csv(OUT / "convergence.csv").set_index("case")
    coverage = pd.read_csv(OUT / "coverage.csv")
    all_ok = g.passed.all()
    rows = []
    for _, r in g.iterrows():
        a = m[(m.arch == r.arch) & (m.stratum == r.stratum)]
        med = (
            a.groupby(["case", "corrected"])
            .median(numeric_only=True)
            .groupby("corrected")
            .median()
        )
        rows.append(
            [
                r.arch,
                r.stratum,
                f"{med.loc[False, 'sw']:.2f} → {med.loc[True, 'sw']:.2f}",
                f"{int(r.sw_improved)}/3",
                f"{100 * r.conflict_error_delta:+.2f}",
                f"{r.sw_delta:+.3f}",
                f"{r.split_floor:.3f}",
                "通过" if r.passed else "未通过",
            ]
        )
    raw = []
    for name in ["dev345", *CASES]:
        row = [name, f"{d.loc[name, 'rhat']:.4f} / {d.loc[name, 'ess']:.0f}"]
        for arch in ("MDN", "NSF"):
            a = m[(m.case == name) & (m.arch == arch)].groupby("corrected")
            v = a.sw.median()
            right = a.sw.agg(["min", "max"]).loc[True]
            row.append(
                f"{v[False]:.2f} → {v[True]:.2f} [{right['min']:.2f}, {right['max']:.2f}]"
            )
        subset = m[m.case == name]
        row.append(f"{subset.ref_conflict.iloc[0] * 100:.1f}%")
        raw.append(row)
    coverrows = []
    for (arch, param), sub in coverage[
        coverage.param.isin(["rho_kg_m3", "q2", "depth_sd"])
    ].groupby(["arch", "param"]):
        vals = sub.groupby("corrected")[["cover68", "cover95"]].median() * 100
        coverrows.append(
            [
                arch,
                param,
                *[
                    f"{vals.loc[False, k]:.1f}% → {vals.loc[True, k]:.1f}%"
                    for k in ("cover68", "cover95")
                ],
            ]
        )
    blind = m[m.case != "dev345"]
    worst = blind[blind.corrected].loc[lambda x: x.max_abs_shift.idxmax()]
    worst_sw = blind[blind.corrected].loc[lambda x: x.sw.idxmax()]
    pri = m[m.case == "dev345"]
    conflict = pri.groupby("corrected").conflict.agg(["min", "max"]) * 100
    failed = g[~g.passed]
    gate_text = (
        "两种架构均通过冻结的九案例试验判据。"
        if all_ok
        else "未通过的项目为 "
        + "、".join(f"{r.arch}/{r.stratum}" for _, r in failed.iterrows())
        + "。"
    )
    link = "../results/koi97_workstream_a/"
    report = f"""# KOI-97.01 Workstream A：轨道–密度边界修正盲测

**{gate_text}** 开发案例 345 单独报告。其余九条光变曲线从新随机流生成，网络预测在查看 MCMC 对照之前已落盘。原始和修正坐标均使用同一 R1 完整事件深度投影、轨道与事件先验、8,160 条训练模拟、256 条旧验证模拟、网络结构和提前停止规则。三个训练种子为 17291、52093、78103。同种子配对比较；同一观测的三个种子只算一个测试案例。[冻结配置与模型校验和]({link}frozen.json)

## 联合后验误差

SW 是沿 64 个固定方向计算的 sliced Wasserstein 距离，使用同一案例的 MCMC 协方差对白化后的九个坐标计量，越小越接近参考。密度和深度离散度使用对数。每个案例先取三个种子的中位数。Δ 按同种子、同案例配对，再在案例内及组内取中位数，因此不一定等于组中位数之差。不相容误差是神经后验与 MCMC 的不相容概率之差的绝对值，单位为百分点。参考底噪来自分开的两组独立链。

{table(["架构", "真密度分组", "SW 原 → 修正", "改善案例", "Δ 不相容误差 (pp)", "配对 Δ SW", "参考底噪", "判据"], rows)}

冻结判据要求两种架构在上下边界各至少改善两个案例，且各组典型的不相容概率误差下降；内部组 SW 增量须小于或等于其分链底噪。这个判据衡量相对改进。达到判据时，仍须检查剩余的绝对误差。

{table(["案例", "最大 R̂ / 最小 ESS", "MDN 原 → 修正 [修正种子范围]", "NSF 原 → 修正 [修正种子范围]", "MCMC 不相容概率"], raw)}

修正后最大单参数中位数偏移出现在 **{worst["case"]} / {worst["arch"]}** 的 **{worst["largest_param"]}**，为 {worst["max_abs_shift"]:.2f} 个 MCMC 中央 68% 半宽（种子 {int(worst["seed"])}）。修正后的最大联合 SW 为 {worst_sw.sw:.2f}（{worst_sw["case"]}，{worst_sw.arch}）。独立的 Monte Carlo 误差、能量距离、两条退化曲线的四分位质量差、相关系数和横向偏移均按每个种子保存。[联合指标]({link}joint_metrics.csv) · [配对变化]({link}paired_changes.csv) · [全部物理分位数]({link}physical_intervals.csv)

![配对训练种子与联合误差]({link}figures/paired_joint_error.png)

## 修正如何传播表观密度误差

记 A = log₁₀ ρ_app，ρ 以 kg/m³ 计。既有模拟器满足 log₁₀ ρ = A − 3 log₁₀[(1+k)/√(1−h²−k²)]，其中 h = e cos ω、k = e sin ω。原坐标先抽 h,k，随后把 A 放入该轨道允许的范围。少数在物理密度边界附近的观测会产生相当多与光变形状不相容的轨道，网络再沿 limb darkening 等方向补偿。

新坐标先让拟合中心与局部 Cholesky 因子描述 **A 与其他形状参数的联合变化**。每个后验样本有独立的 A。给定 h 和该次抽到的 A，反解物理密度上下界得到允许的 k 区间。把标准化 eclipse 分量在这个区间上的截断正态 CDF 映射到无界正态坐标；对逆映射及物理密度评分使用相应 Jacobian。这个可逆变换只重新表达训练标签，保留原有在 h,k 上的测量约束及先验。epoch 使用恢复的轨道计算。形状拟合误差不会被当作额外的独立测量再次加入 likelihood。[坐标实现](../scripts/koi97_orbit_bounds.py)

“不相容”诊断把每个后验样本的 h,k 与**同一个拟合中心**配对，检查由此推得的密度是否越界。它使用点估计作为可比较的探针；拟合本身有误差，所以即使对精确参考也可能大于零。案例 345 上，六个模型组合的这一比例从 {conflict.loc[False, "min"]:.1f}–{conflict.loc[False, "max"]:.1f}% 降至 {conflict.loc[True, "min"]:.1f}–{conflict.loc[True, "max"]:.1f}%，参考为 {100 * pri.ref_conflict.iloc[0]:.2f}%。[每例拟合标准误与 MCMC 的 A 离散度]({link}cases.csv)

## 盲测与参考链

按原先验拒绝抽样选择真 log₁₀ ρ 在 [2.1,2.125]、[3.375,3.4] 和 [2.5,3.0] 的各三例。每一侧第三例还要求真 A 越过对应的物理边界，以主动检验退化。只在构造测试题时使用这些选择条件；所有推断仍使用完整原先验。公开的冻结盲测种子为 930715。MCMC 的目标是相同 R1 观测、相同的完整折叠–事件协方差及相同的物理支持。

部分独立提议链混合失败。保留这些尝试；结果只使用通过闸门的生产链。替代采样器用粗网格 batman 和固定的 nuisance 协方差载荷加速提议，允许深度方差变化，并用精确 R1 与近似目标的对数密度差进行 Metropolis 校正。先导样本只用于构造提议。每例使用四条独立生产链，要求所有物理参数 split/folded R̂ ≤ 1.01 且 ESS ≥ 400。初始神经提议不会作为参考后验样本直接计入。[逐例链文件名与诊断]({link}convergence.csv) · [参考采样代码](../scripts/koi97_workstream_delayed.py)

## Corner plots

[全部 corner plots，PDF]({link}figures/blind_corners.pdf) 包含开发例与九个盲例。每种架构各给出四参数特写及九参数全图。显示预先固定的第一个种子；橙色是原模型，蓝色是修正模型，黑色是对应 MCMC；加号标记注入真值。实线和点线表示近似 68% 和 95% 的二维边缘高密度区域。各方法共用坐标、分箱和物理单位。其余种子的离散度见上表及配对图。

[开发例]({link}figures/dev345_NSF.png) · [新下边界例]({link}figures/lower3_NSF.png) · [新上边界例]({link}figures/upper3_NSF.png) · [内部例]({link}figures/interior1_NSF.png)

## 附加的先验预测检查

另用种子 930716 生成 256 条未筛选的先验预测观测，每个模型每例 512 个后验样本。下表为三个种子覆盖率的中位数，病例内共用同一模拟实现。名义 68% 处的二项标准误约为 2.9 个百分点。此检查独立于九例压力测试的冻结判据。按真密度筛出的边界案例不能用于估计无条件覆盖率。

{table(["架构", "参数", "68% 覆盖率 原 → 修正", "95% 覆盖率 原 → 修正"], coverrows)}

本轮支持的结论局限于这颗星的固定观测设计和高斯事件模型。每组仅三例，三个训练种子也共用训练集；能检验优化稳定性，不能估计更换训练模拟后的变异。此次比较检验的是包含抽样 A、三角顺序和条件 CDF 的整体修正，各组成部分的单独效应未测量。真实噪声失配、选择效应和跨 KOI 泛化仍需独立评估。[各参数覆盖率]({link}coverage.csv)

## 科学判断与下一步

建议保留这项修正作为 R1 的训练坐标。六个新边界案例的两种架构都改善，但下边界组仍有约 1 个白化单位的联合误差，分链参考值约为 0.11。NSF 在三个内部案例上均有小幅退步。通过预先设定的相对改善判据，还不足以支持扩展参数或星表。

下一项小实验应聚焦事件深度离散度。在内部案例 interior1 上，MCMC 的事件深度离散度为平均凌星深度的 2.63% [2.44%, 2.86%]，修正 MDN（种子 52093）给出 3.84% [2.27%, 8.59%]。可将此例用于开发，在同一校正坐标和原先验下检查用于预测离散度的事件投影统计量，再用独立生成的内部案例验证。对 limb-darkening 参数 q₂，应另用未分层的先验预测模拟复核 68% 覆盖率。

## 复现

在项目根目录运行 `sh scripts/run_koi97_workstream_a.sh`。运行顺序为训练、345 开发检查、冻结、盲测预测、matched MCMC、联合指标、图表与报告。旧训练分片与旧检查点均为只读输入。新结果位于 [results/koi97_workstream_a]({link})。种子 17291 下两个原模型与前轮保存的全部张量逐一相等。
"""
    path = OUT.parent.parent / "reports/koi97_workstream_a.md"
    path.write_text(report)


if __name__ == "__main__":
    main()
