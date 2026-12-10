"""Render the interpretation alongside the numerical outputs for this experiment."""
import json
import numpy as np
import pandas as pd
from koi98_gp import ROOT,OUT
from koi98_gp_results import KERNEL
from koi98_gp_prediction import chain

def table(header,rows):
    return '\n'.join(['| '+' | '.join(header)+' |','|'+'---|'*len(header)]+['| '+' | '.join(map(str,r))+' |' for r in rows])
def interval(q):return f'{q[2]:.1f} [{q[1]:.1f}, {q[3]:.1f}]'
def percent(v):return f'{v*100:.1f}%'
def main():
    post=pd.read_csv(OUT/'posteriors.csv');scores=pd.read_csv(OUT/'quarter_scores.csv')
    sim=pd.read_csv(OUT/'synthetic_summary.csv');inj=pd.read_csv(OUT/'full_injection.csv')
    oot=pd.read_csv(OUT/'oot_noise.csv');spectrum=pd.read_csv(OUT/'holdout_lag_spectrum.csv')
    primary=post[(post.tag=='98_all')&(post.dilution=='contrast')].sort_values('kernel')
    single=post[post.tag=='98_nodil'].sort_values('kernel')
    img=post[post.dilution=='imaging'].sort_values('kernel')
    im0=json.loads((OUT/'white_imaging.json').read_text())
    text=['# KOI-98.01 的短时相关噪声和稀释修正',
      '**结论。** 在同一批 132 次凌星、184,977 个短曝光点上，逐事件高斯过程改变了对未见季度光变的预测。伴星稀释仍是影响密度中心值的主要设定。下表为物理密度的中位数和等尾可信区间；相对半宽等于 (P84 − P16)/(2 P50)。']
    rows=[]
    for r,n in zip(primary.itertuples(),single.itertuples()):
        rows.append([KERNEL[r.kernel],f'{r.median:.1f} [{r.lo68:.1f}, {r.hi68:.1f}]',f'[{r.lo95:.1f}, {r.hi95:.1f}]',percent(r.frac68),f'{n.median:.1f} [{n.lo68:.1f}, {n.hi68:.1f}]',f'{r.median-n.median:+.1f}'])
    text.append(table(['光度噪声','含伴星 ρ，kg/m³（68%）','95%','68% 相对半宽','单光源 ρ（68%）','两中位数之差'],rows))
    mc=pd.read_csv(OUT/'quantile_mcse.csv');mc=mc[(mc.tag=='98_all')&(mc.dilution=='contrast')].sort_values('kernel')
    text.append('白噪声、OU、Matérn 三个密度中位数的分批蒙特卡洛标准误分别约为 '+ '、'.join(f'{v:.1f}' for v in mc.median_mcse)+' kg/m³。每条链切成四个时间批次，按 16 个批次量化数值误差。小幅核间差异需结合这一误差解读。[分位数数值误差](../results/koi98_correlated_noise/quantile_mcse.csv)')
    text.append('每行的差值是同一观测在两种不同稀释假设下的中心值对照。未给不同模型的独立抽样值强行配对来构造差值后验。星震密度 224 ± 14 kg/m³ 仅作拟合后外部比较。[密度和稀释图](../results/koi98_correlated_noise/density_dilution.png)')
    text.extend(['## 凌星外证据','保留时间间隙，在同一事件内按实际 SC cadence 编号配对。选择 |DT| > 0.75 × 目录 T14 的点，按正式误差标准化并仅在凌星外去除各段既定阶数的多项式。深度项在此区间消失。该诊断比单纯对全曲线残差算 ACF 更能区分基线与小时内结构。132 个事件中 100 个的一阶相关为正，11 个季度的一阶相关均为正（约 0.017–0.038）。季度平均在 lag 1、5、10 约为 0.027、0.016、0.006。长 lag 可有回升和变号。图中黑色带按事件 bootstrap，逐事件、逐季度和测量对数均已保存。[分季度与逐事件 ACF](../results/koi98_correlated_noise/acf.png) · [逐事件记录](../results/koi98_correlated_noise/acf_events.csv)'])
    rows=[]
    for r in oot[oot.train=='all'].itertuples():
        rows.append([KERNEL[r.kernel],f'{r.amp_ppm50:.1f} [{r.amp_ppm16:.1f}, {r.amp_ppm84:.1f}]',f'{r.tau_min50:.1f} [{r.tau_min16:.1f}, {r.tau_min84:.1f}]',f'{r.tau_min50*(1 if r.kernel==1 else 1.239):.1f}'])
    text.append(table(['仅用 115,766 个凌星外点','RMS，ppm（68%）','核尺度，分钟（68%）','相关降至 1/e，分钟'],rows))
    r=oot[(oot.train=='all')&(oot.kernel==1)].iloc[0]
    ratios=[np.sqrt(1+(r.amp_ppm50/317.27)**2*(1+2*sum((1-np.arange(1,n)/n)*np.exp(-.9808*np.arange(1,n)/r.tau_min50)))) for n in [1,15,60]]
    text.append(f'典型事件的正式单点误差约 317 ppm。按凌星外 OU 中位数，在规则、无缺口且相同正式误差的简化情形下，1、15、60 个 cadence 的均值标准误分别为仅用正式白噪声计算的 {ratios[0]:.3f}、{ratios[1]:.3f}、{ratios[2]:.3f} 倍。这说明单点效应较小，但折叠或连续平均时会累积。凌星外积分按各训练集单独重复，采用固定 log 先验，二维积分格边缘质量均低于 0.00003。[各训练集的凌星外积分](../results/koi98_correlated_noise/oot_noise.csv)')
    text.extend(['## 物理模型、噪声模型与数值核验',
    '沿用归档的宿主、星历、有效几何、自由二次临边昏暗、Shabram 次食分量和稀释先验。P 固定，放开全局历元。半径比、冲击参数、以 kg/m³ 计的 log₁₀ρ ∼ U(0,6) 等与上轮一致。使用尚未除去各事件多项式的归一化 SAP，保留原始质量掩膜、时间和 FLUX_ERR，以及 58.85 秒曝光的五点 batman 积分。逐段模型为 y = m + m Bβ + (m−1)d + ε；m 为已稀释凌星形状，β 的各分量标准差为 0.05，d ∼ N(0,s_d²)，ln s_d ∼ U(−8,−2)。[物理先验、输入哈希和 KOI-97 数值对照](koi98_full_window.md)',
    'N0 使用正式的对角白噪声。N1、N2 在同一对角项上加事件内平稳协方差。令 u=|Δt|/τ，N1 为 A² exp(−u)，N2 为 A²(1+√3u) exp(−√3u)。A、τ 在全时间段共用，各事件的过程实现独立。两个核均设 ln A 和 ln τ 的独立均匀先验，范围分别为 1–250 ppm 和 0.5–30 分钟。GP 描述曝光平均后的通量扰动。上界限制了它模拟小时级凌星形状的能力。所有先验、核和检验在查看本轮留出得分前固定。凌星外后验仅用来诊断，全窗口联合后验从原先验出发，凌星外数据只计一次。[比较协议](../results/koi98_correlated_noise/protocol.md)',
    '按事件重置为平稳状态，以实际时间差计算 OU 一维或精确 Matérn-3/2 二维 Kalman innovations。同一变换作用于残差与全部随机效应设计列，再做低秩高斯积分，保留两个行列式和每个测量的归一化常数。似然成本对点数线性。与含间隙、跨事件和异方差的稠密高斯直接求解对照；另检查独立模拟器的方差、相关衰减和事件重置。把 GP 振幅设为零时，三块的逐事件 log L 与归档相差不到 5×10⁻¹¹；另抽后验样本重算白噪声整块得分，相差 0.14–1.04 个 log 单位。[数值核验](../results/koi98_correlated_noise/white_parity.csv) · [状态空间方法](https://doi.org/10.1109/MLSP.2010.5589113)'])
    text.append('## 完整季度留出')
    text.append('每次仅在另外两个季度块拟合物理量、深度离散度和两个噪声超参数。评分为对整块所有测量的联合对数预测密度，先在每个新事件积分基线、深度与 GP，再对同一训练后验的全局参数积分。新事件的通量未参与这一预测。对三个既往已披露失配的时间块全部报告两个核；这里是回溯性时间块交叉验证，未保留独立的第四块用于事后挑选核。')
    rows=[]
    for r in scores.itertuples():
        d=post[(post.tag==f'98_omit{r.block}')&(post.kernel==r.kernel)].iloc[0]
        rows.append([['Q3–6','Q7–9','Q10–13'][r.block-1],KERNEL[r.kernel],f'{d["median"]:.1f} [{d.lo68:.1f}, {d.hi68:.1f}]',f'{r.score:.1f}',f'{r.gain:+.1f}',f'{r.lag1:.3f} [{r.lag1lo:.3f},{r.lag1hi:.3f}]',f'{r.rms:.1f} [{r.rmslo:.1f},{r.rmshi:.1f}]',f'{r.depth_p:.2f}'])
    text.append(table(['留出','噪声','训练块 ρ（68%）','整块 log score','ΔN0','lag 1 实测 [预测95%]','折叠 RMS ppm [预测95%]','深度上尾概率'],rows))
    text.append('相位图和残差摘要使用预先固定的同一算子处理留出数据与模拟副本。折叠图从该事件的凌星外测量估计局部基线；单点散布与 lag 1 用相同的白噪声投影算子扣除事件效应，以保留诊断可比性。上述操作只用于比较已生成的预测与真实测量。深度检验另以各噪声模型的正确度量投影。每个相关噪声拟合使用 4×320 个训练后验抽样评分、160 个全时序预测副本；长 lag 图另用 200 个副本，阴影为逐点区间，不能读成同时置信带。链间得分极差、逐事件积分后的得分和单点散布见表。[留出得分](../results/koi98_correlated_noise/quarter_scores.csv) · [留出诊断图](../results/koi98_correlated_noise/predictive_checks.png) · [相位残差](../results/koi98_correlated_noise/heldout_phase.png) · [各时间块 ACF](../results/koi98_correlated_noise/holdout_acf.png)')
    for k in (1,2):
        d=scores[scores.kernel==k];inside=lambda col,lo,hi:int(((d[col]>=d[lo])&(d[col]<=d[hi])).sum())
        text.append(f'{KERNEL[k]} 的整块得分在 {sum(d.gain>0)}/3 块超过 N0。lag 1、84 箱折叠 RMS、凌星外标准化单点散布分别在 {inside("lag1","lag1lo","lag1hi")}/3、{inside("rms","rmslo","rmshi")}/3、{inside("oot_sd","oot_lo","oot_hi")}/3 块落入各自预测 95% 范围。')
    text.append('Q3–Q6 的单点散布低于两个 GP 的预测下界，提示在完整正式误差上再加红噪声可能高估了这段的总方差。Q7–Q9 的相邻点相关仍略高于两个核的预测上限；160 个副本使临界分位数有可见误差。Q10–Q13 的折叠 RMS 在两个核下仍偏高。长 lag 的逐点预测也有局部偏离。整块得分的后验积分权重 ESS 最小约 12；链间差异和逐事件得分支持相对白噪声的提升，对于两个相关核之间的小差别则不足以判定普适优劣。')
    text.append('## 深度波动、轨道退化与成像敏感性')
    corr=pd.read_csv(OUT/'rho_correlations.csv')
    rows=[]
    for r in primary.itertuples():
        c=corr[(corr.tag=='98_all')&(corr.dilution=='contrast')&(corr.kernel==r.kernel)].set_index('pair').pearson
        rows.append([KERNEL[r.kernel],f'{100*r.depth_sd50:.2f} [{100*r.depth_sd16:.2f}, {100*r.depth_sd84:.2f}]',f'{r.fraction50:.3f} [{r.fraction16:.3f}, {r.fraction84:.3f}]',*[f'{c["rho__"+name]:+.3f}' for name in ['k','eccentricity','q1','q2','host_fraction']]])
    text.append(table(['噪声','s_d（平均深度的 %）','主星光份额','corr(ρ,k)','corr(ρ,e)','corr(ρ,q1)','corr(ρ,q2)','corr(ρ,f_A)'],rows))
    text.append('ρ 仍沿 e sinω 的轨道速度退化方向变化。噪声设定和稀释修正是两个可分辨的敏感性来源。三种噪声下的稀释先验相同，星震数据未用于选择先验或决定核。[完整参数关联](../results/koi98_correlated_noise/rho_correlations.csv)')
    text.append('主分析保留 ΔKp ∼ N(0.44,0.10²) mag。Buchhave 等在多波段成像、等时线与凌星解之间迭代；这项 Kepler 波段约束有共用凌星信息的可能。另用 Furlan 表 9 的主星半径修正因子 R ∼ N(1.3174,0.0493²)，限 R≥1，换算 f_A=R⁻²，以两个先验在 f_A 上的密度比（含 Jacobian）替换原先验。这是对同一伴星的另一种成像到 Kepler 波段的换算，不能把两项测量相乘。两个模型都假定行星绕主星，伴星光按同一比例进入各季度的孔径。[Buchhave 等，§5](https://doi.org/10.1088/0067-0049/197/1/3) · [Furlan 等，表 9](https://doi.org/10.3847/1538-3881/153/2/71)')
    text.append('替代成像约束下的物理密度分别为 '+ '、'.join([f'N0 {interval(im0["quantiles"][0])}']+[f'{KERNEL[r.kernel]} {r.median:.1f} [{r.lo68:.1f}, {r.hi68:.1f}]（收敛门槛{"通过" if r.passed else "未通过"}）' for r in img.itertuples()])+f' kg/m³。白噪声此行使用归档链重加权，权重 ESS {im0["weight_ess"]:.0f}/{im0["draws"]}；尾部依赖原链的支持。')
    text.append('## 已知真值的独立检验')
    design=json.loads((OUT/'synthetic_design.json').read_text())
    text.append(f'每种核独立生成 {design["samples_per_kernel"]} 组观测，使用四个完整真实时间窗，覆盖 0–3 阶基线。每次重新生成宿主几何、次食分量、稀释、逐事件基线、深度波动、GP 和正式白噪声。局部物理试验分布由归档 N0 原生参数池加 0.08 倍协方差平方根的连续高斯扰动构成，通过物理支持检查。A、τ 的试验先验为 log-uniform(18–110 ppm) 和 log-uniform(1–22 min)。真值与 {design["independent_prior_bank"]:,} 个积分候选独立；对同一联合试验先验，用准确的事件似然积分所有参数。星震信息不参与。此检验针对类似 KOI-98 的局部几何和四事件设计；其覆盖率不能直接移用于 132 事件及宽物理先验。')
    rows=[]
    for r in sim[sim.param=='rho'].itertuples():
        rows.append([KERNEL[r.truth_kernel],KERNEL[r.infer_kernel],f'{percent(r.coverage68)} [{percent(r.lower68)}, {percent(r.upper68)}]',f'{percent(r.coverage95)} [{percent(r.lower95)}, {percent(r.upper95)}]',f'{r.bias:+.1f}',f'{r.mean_width68:.1f}',f'{r.median_ess:.0f} / {r.min_ess:.0f}'])
    text.append(table(['模拟真值','拟合','68% 覆盖 [二项95%]','95% 覆盖 [二项95%]','中位数平均误差 kg/m³','平均68%全宽','权重 ESS 中位/最小'],rows))
    text.append('两个白噪声对照使用完全相同的合成光变。每种真值 128 例的二项区间只描述有限案例波动，未计入共用有限积分样本池的数值误差。物理密度受轨道退化限制；这些局部覆盖结果对细小的噪声模型差异辨识力有限。振幅、时间尺度、深度离散度的覆盖及积分池分半复核均已另存。[合成覆盖图](../results/koi98_correlated_noise/synthetic_coverage.png) · [全部覆盖结果](../results/koi98_correlated_noise/synthetic_summary.csv) · [逐案例真值和区间](../results/koi98_correlated_noise/synthetic_cases.csv)')
    text.append('四事件局部试验的 OU 和 Matérn 匹配模型，密度后验中位数的平均有符号误差约为 +0.6 和 −7.6 kg/m³，跨案例标准误约为 3.2 和 3.5 kg/m³。两组真值均值为 238.6 与 246.8，两组后验中位数的平均值都约为 239.2 kg/m³。白噪声对照也有相近的偏移，提示局部设计中对几何的辨识较弱、结果向局部先验中心收缩。')
    rows=[]
    for r in inj[inj.param=='rho'].itertuples():
        rows.append([KERNEL[r.truth_kernel],KERNEL[r.fit_kernel],f'{r.truth:.1f}',f'{r.median:.1f} [{r.q16:.1f}, {r.q84:.1f}]',f'{r.weight_ess:.1f}',f'{r.max_weight:.3f}',f'{r.rho_median_spread:.1f}'])
    text.append('另在全部 132 个窗口各注入一个 OU 或 Matérn 实例，固定一个典型几何，重新抽取每个事件的基线、深度与噪声。用实测后验作为数值提议，将每个样本按完整模拟和真实对数似然之差重加权，先验仍为真实分析的宽先验。下表同时披露权重集中程度；低 ESS 的行只能诊断提议与注入后验重叠不足，两次注入无法度量全窗口覆盖率。')
    text.append(table(['注入','拟合','真 ρ','重加权 ρ（68%）','权重 ESS','最大权重','链间密度中位数极差'],rows))
    direct=pd.concat([pd.read_csv(p) for p in sorted(OUT.glob('direct_recovery_*.csv'))])
    rows=[]
    for r in direct[direct.param=='rho'].itertuples():
        rows.append([KERNEL[r.truth_kernel],KERNEL[r.fit_kernel],f'{r.truth:.1f}',f'{r.median:.1f} [{r.q16:.1f}, {r.q84:.1f}]',f'[{r.q025:.1f}, {r.q975:.1f}]',f'{r.ess:.0f}',f'{r.batch_median_range:.1f}'])
    text.append('为绕开提议重叠不足，另生成两份全窗口光变，预指定物理密度 215 和 265 kg/m³，调整轨道分量使凌星仍接近本星的观测几何。OU 真值为 54 ppm、13 分钟，Matérn 为 51 ppm、10.5 分钟。对每份注入从头优化和适配提议，并用宽物理先验及完整似然纠正最终 6,500 个独立提议；若权重 ESS 小于 400，再适配一次并使用 16,000 个新提议。真值只用来生成观测和初始化优化。最终权重、独立批次稳定性和噪声超参数回收均保存。')
    text.append(table(['真噪声','拟合','真 ρ','直接回收 ρ（68%）','95%','权重 ESS','四批中位数极差'],rows))
    matched=direct[(direct.truth_kernel==direct.fit_kernel)&(direct.param.isin(['amp','tau']))]
    rows=[[KERNEL[r.truth_kernel],r.param,f'{r.truth:.1f}',f'{r.median:.1f} [{r.q16:.1f}, {r.q84:.1f}]',f'[{r.q025:.1f}, {r.q975:.1f}]'] for r in matched.itertuples()]
    text.append(table(['全窗口注入','参数（amp 为 ppm，tau 为分钟）','真值','回收（68%）','95%'],rows))
    text.append('两份全窗口注入的匹配核均回收了包含真密度的 95% 区间。Matérn 注入的真密度 265 kg/m³ 接近 68% 区间上缘，按最终数值略在其外。它说明光变可有良好的形状回收，同时物理密度中心仍沿偏心退化方向移动。完整设计只有两例，不能据此估算 68% 或 95% 的覆盖频率。')
    text.append('## 抽样质量与决策')
    rows=[]
    for r in post[post.kernel>0].itertuples():
        rows.append([r.tag,r.dilution,KERNEL[r.kernel],f'{r.rhat:.4f}',f'{r.min_ess:.0f}',f'{r.rho_ess:.0f}',f'{r.seconds/60:.1f}', '通过' if r.passed else '未通过'])
    text.append(table(['拟合','光源','核','最大 R̂','最小 ESS','ρ ESS','所选运行分钟','门槛'],rows))
    text.append('每次拟合用 4 条链，对物理与计算坐标一起检查秩归一 split/folded R̂≤1.01 和最小自相关 ESS≥400。固定提议的独立 Metropolis 后，困难情况用全局独立和对称局部 Metropolis 连续转移；同一时间块的白噪声链只提供数值提议。较宽的成像约束增加了稀释与几何之间的采样难度。另用可逆的弦长及稀释深度坐标，在可用区域加入沿小行星近似强度系数的提议；接受概率使用完整有限行星模型和变换 Jacobian。所有尝试单独保存。原生坐标的替代成像 OU 链在 9,600 次混合转移仍有 R̂=1.047，单用另一种光学坐标的 12,000 步链为 1.012；两组阶段链用于复核，最终采用通过门槛的样本。表中耗时为该机并行负载下选中运行的墙钟时间，另有 pilot 与未通过的短链。归档 N0 主链 R̂=1.0015、最小 ESS 3443。单独由 N0 合法后验向相关噪声目标作似然比复核；有限的有效权重限制了该复核对密度远尾的精度。[参数区间与耗时](../results/koi98_correlated_noise/posteriors.csv) · [独立重加权核验](../results/koi98_correlated_noise/bridge_98_all.csv)')
    text.append('**CONDITIONAL GO。** 可以在声明的主星宿主、伴星测光约束与噪声模型下报告 KOI-98.01 的稀释敏感性，并使用整块留出预测评价模型。对真实恒星的绝对覆盖率、跨宿主推广和事后核选择保留判断。优先在相同物理模型上检验正式白噪声尺度与短时相关方差能否分开识别，并保留未用于模型设计的独立时段或另一数据源。随后核查逐季度孔径中伴星的光份额。上游事件选择、非对称离群点剔除、归一化、伴随事件掩膜及多项式选阶均作为给定条件，当前模拟没有重演这些步骤。')
    text.append('## 复现')
    text.append('从项目根目录运行 `bash scripts/run_koi98_gp.sh`。需要已有逐事件缓存和归档链、项目 Python 环境以及 C 编译器。种子、保留链、参数列、逐事件 ACF、整块预测样本及数值检验均位于单独结果目录。两个核和所有区间以物理单位输出；GP 参数列为 RMS ppm、尺度分钟。[数据哈希与运行环境](../results/koi98_correlated_noise/run_manifest.json) · [脚本入口](../scripts/run_koi98_gp.sh) · [输出目录](../results/koi98_correlated_noise/) · [测试日志](../results/koi98_correlated_noise/tests.log)')
    (ROOT/'reports/koi98_correlated_noise.md').write_text('\n\n'.join(text)+'\n')
if __name__=='__main__':main()

