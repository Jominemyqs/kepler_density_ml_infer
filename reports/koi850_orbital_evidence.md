# KOI-850.01 的轨道、孔径及外部恒星标尺

2026-12-08 查询。Kepler-702 b = K00850.01，宿主 KIC 6291653 = TIC 138430864 = 2MASS J19353074+4139423 = Gaia DR3 2077424210192781440。ExoFOP 同时列出这些标识；APOGEE 合并光谱也给出相同的 Gaia EDR3 源编号。17 个 Kepler 长曝光 FITS 的 KEPLERID 均为 6291653。周期为 10.526294577 d。[目标记录](https://exofop.ipac.caltech.edu/tess/target.php?id=138430864) · [原始表和查询快照](../data/metadata/koi850_audit)

## 能提供什么轨道信息

| 证据 | 直接观测与可使用范围 |
|---|---|
| Sandford & Kipping 的 occultation 组 | 项目归档给出原文舍入的 log₁₀ρ = 3.6 ± 0.1，单位基于 kg/m³。原文取次食类目标的偏心分量约束，联合拟合另一套基线和非线性临边模型。该密度与本次使用相同任务的凌星。 |
| Shabram 等表 1 | h = e cosω 为 −0.01543 (+0.05830/−0.06948)，k = e sinω 为 +0.00094 (+0.05208/−0.05235)。来源是 Kepler Q0–12 SAP 主凌星和次食联合拟合，分析已含轨道及恒星模型假设。次食相位主要约束 h，两次食事件的相对时长提供关于 k 的信息。本项目的历史实现用两个独立标准正态变量按正负侧分别缩放至公布误差，丢失原后验的相关性。当前拟合块与该文共享 Q4–12 的主凌星，无法从表中抽出独立次食似然。 |
| NASA 行星参数与文献 | 核查该行星的 10 条 PS 方案，未给出 RV 半振幅。多条 KOI 管道记录把 e 固定为 0，无测量误差；统计验证、从凌星更新周期或时刻也不会提供完整轨道。Santerne 的 SOPHIE 样本查询未匹配这个 KOI。ExoFOP 的 spectroscopy 栏为空，APOGEE 的原始巡天数据另外可得。 |
| APOGEE DR17 | 逐次光谱提供独立速度。用 Kepler 周期与历元定位轨道相位，仅将**速度似然**乘入弱 h,k 先验模型。没有检索到可直接使用的独立高精度 RV 偏心率解。 |
| 晚期 Kepler 次食 | 对原研究结束后的 Q13–17 另取远离主凌星的曝光。从 Q13–15 搜索、Q16–17 复核，未达到事先登记的双阶段标准。未恢复可用于拟合的独立次食时刻或时长。 |

[Sandford & Kipping](https://arxiv.org/abs/1710.07293) · [Shabram 等，表 1 及光变模型](https://doi.org/10.3847/0004-637X/820/2/93) · [NASA 行星参数结果](../data/metadata/koi850_audit/ps.csv) · [SOPHIE 查询](../data/metadata/koi850_audit/sophie.tsv)

**APOGEE 数据量与辨识度。** allVisit 返回 25 个不同曝光访问编号，24 个有速度。按冻结的误差与质量位规则保留 22 个，跨度 263.0 d，正式单次误差 83–326 m/s，中位数 125 m/s。22 个访问均带有探测器 persistence 警告（5 个 SFlag=512，17 个 =1024）。采用 VHelio 及单次 e_RV，未将 allStar 的平均速度或 Gaia 的空 RV 栏再当一份测量。按 APO 位置和目标方向把访问 JD 按 UTC 转 BJD_TDB；表内 JD 仅保留到 0.001 天。模型假定同一稳定轨道及同一平均速度，无长期加速度。保留星历误差的全局历元项，固定已测周期。[访问和筛选结果](../results/koi850_audit/rv_visits.csv) · [原始巡天表](https://cdsarc.cds.unistra.fr/viz-bin/cat/III/286) · [DR17 RV 定义](https://www.sdss4.org/dr17/irspec/radialvelocities/)

速度模型在给定 h,k 后积分常数零点、正半正态 K（尺度 500 m/s）和对数均匀 jitter（10–500 m/s）。仅速度加参考星历时，k 的 68% 区间从先验 [−0.099,+0.098] 到 [−0.091,+0.107]。K 的中位数 32 m/s，95% 等尾区间 [1.4,118] m/s；先验为连续正振幅，正的分位点本身不能证明检出。与常速度比较的 log Bayes factor 为 −2.38，依赖所选振幅先验。h,k 联合后验相对弱先验的 KL 信息量约 0.048 nat。单独改成分板零点、保留 SNR≥10 的访问或把 K 的尺度放宽一倍时，M1 恒星密度中位数为 2864、2841、2815 kg/m³。求积从 32 加密至 64 点的最大对数似然差约 1.3×10⁻¹³（64 个抽样点）。[冻结的 RV 分析](../results/koi850_audit/rv_protocol.md) · [分位数与敏感性结果](../results/koi850_audit/rv_result.json)

**次食复核。** 对每轨道每个试探相位拟合局部线性基线，采用长曝光积分的有限时长模板和事件聚类标准误。Q13–15 搜索 0.40–0.60 的 81 个相位，峰值在 0.4525，99 ± 43 ppm，26 次事件；4,096 次整轨道符号随机化给搜索校正 p=0.589。Q16–17 在该相位测得 −17 ± 66 ppm，10 次事件。合并数据在固定 0.5 相位为 12 ± 38 ppm。该检验条件于给定时长、相位范围和共有的主凌星星历，对更浅、时长不同或在区间外的次食灵敏度有限。[冻结规则](../results/koi850_audit/occultation_protocol.md) · [逐相位结果](../results/koi850_audit/secondary.csv)

## 稀释与孔径

Furlan 表 2、3 记录 Palomar 1.5 m Robo-AO 于 2014-08-26 的 LP600 成像，伴星计数为零，列出的典型 PSF 为 0.15″。Furlan 的该行缺目标专属对比度值。ExoFOP 的同次观测记录 PSF 0.12″、4.5″ 处估计对比度 4.5 mag。单一分离点不能给出整条检出曲线。[Furlan 目录](https://doi.org/10.3847/1538-3881/153/2/71) · [目标级成像观测](../data/metadata/koi850_audit/exofop.json)

- Q1–17 的 DR25 长曝光 FITS 均为 CROWDSAP=1.0000；FLFRCSAP 为 0.6728–0.8453，后者是目标自身通量被孔径接收的份额。每季度将近邻坐标通过 FITS WCS 投到 optimal-aperture 位掩膜。目标质心 17/17 在孔径内，约 20″ 锥搜中的其他四个 Gaia 源均为 0/17。19.67″ 处 KIC 6291654 比目标亮 1.75 G mag，视差 0.692±0.013 mas，最近的最优像素中心仍距其 4.01 像素。位置采用目录坐标，未拟合逐曝光 PRF 和抖动。[季度头及 FITS 校验和](../data/metadata/koi850_audit/fits_quarters.csv) · [Gaia 近邻](../data/metadata/koi850_audit/neighbors.csv)
- **Gaia 锥搜会漏掉孔径内的暗源。** ExoFOP 的 UKIRT J 波段清单在 30″ 内有 18 条记录。距目标 4.637″ 的源 J=18.472±0.137，清单将它分类为延展源的概率为 0.994。其质心落在 11/17 个季度孔径内。另两条较近的暗源在 6.63″ 和 7.90″，质心均在孔径外。UBV 清单中最近的非目标源约 19.9″。4.637″ 源的 Kp 差值 4.644 mag 来自统一假定的 Kp−J 颜色，折算总流量比约 1.39%，对延展源尤不确定；实际进入各季度的 Kepler 通量未获独立测量。目录也没有确认它是物理伴星。[UKIRT 原清单](../data/metadata/koi850_audit/ukirt.src) · [逐季度位置](../data/metadata/koi850_audit/ukirt_apertures.csv) · [光学清单](../data/metadata/koi850_audit/ubv.src)

## Gaia 密度的来源与局限

原项目冻结外部参照为 Berger 等 GKTH **v1** 的等时线密度 1.161745 (+0.249057/−0.248559) ρ☉，质量 0.856 M☉、半径 0.897 R☉。该行输入包含 BP/RP、零点修正视差 1.044945±0.0243 mas 和来源标为 Poly 的金属丰度 +0.073±0.15。正式刊本改用 APOGEE 金属丰度 +0.127±0.150，并给出 0.875 M☉、0.899 R☉、1.170 (+0.238/−0.253) ρ☉。同一项目换版，因此两组数字共享 Gaia 数据与恒星建模，不能计为两个独立验证样本。刊本的恒星密度计算使用恒星观测，行星半径比在行星表中单列；没有证据表明此处恒星等时线拟合用了凌星时长或凌星密度。刊本金属丰度与本文新增 RV 来自同一光谱巡天的不同观测量。[v1 归档](https://arxiv.org/abs/2301.11338v1) · [正式刊本与字段](https://cdsarc.cds.unistra.fr/viz-bin/ReadMe/J/AJ/171/23) · [刊本恒星行](../data/metadata/koi850_audit/berger_table3.tsv)

Gaia 源表的**原始**视差为 1.01815±0.02426 mas，RUWE=1.036，27 个可见期，五参数解，duplicated_source=false，ipd_frac_multi_peak=0，astrometric_excess_noise_sig=0.414，non_single_star 标志为 0。未见明显天体测量质量警报。恒星演化轨道、消光、金属丰度、未分辨光源仍可共同影响半径和密度。两版本密度差约 12 kg/m³，小于各自约 350 kg/m³ 的目录不确定度。质量及半径后验相关，评分直接使用目录的密度及误差。[Gaia 源表结果](../data/metadata/koi850_audit/gaia_cone.csv) · [原始查询和校验和](../data/metadata/koi850_audit/queries.json)

**同一 Gaia 数据的另一种恒星模型。** DR3 官方 Apsis 的 GSP-Phot 对该源采用 PHOENIX，目录半径 0.9753 R☉、log g=4.4313（cgs）；FLAME 有半径 0.9677 R☉，质量栏为空。通过 DR3 DataLink 获取了 100 个 GSP-Phot 联合样本，在每个样本上算 ρ=3g/(4πGR)，得到 1444 [1397,1509] kg/m³，95% [1323,1564]。log g 与半径的抽样相关为 −0.995。这个模型给出更低的中心；该区间仅反映模型内部抽样。GSP-Phot 团队报告形式误差可低估外部偏差，因此保留冻结的 GKTH 测量核作为预测评分基准。几个 Gaia 估计共享观测与恒星演化假设。[源的联合抽样及计算](../results/koi850_audit/gspphot_check.json) · [Gaia DR3 GSP-Phot 验证](https://gea.esac.esa.int/archive/documentation/GDR3/Data_analysis/chap_cu8par/sec_cu8par_apsis/ssec_cu8par_apsis_gspphot.html)
