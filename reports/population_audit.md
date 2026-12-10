# 67 个 KOI 的真实光变与轨道证据审计

2026-12-07。分析单位为 KIC。Chengnuo 主样本共有 **67 个 KOI、58 颗宿主**。其中 49 颗在本批只有一个 KOI，另外 9 颗各有两个。单独分析的 2925.01、7430.01 保留在原始发布包的另一文件。四颗星震基准与主样本有重叠。读取主 FITS 时验证 SHA-256 为 `4f6ce80cf34b0dabc05ec0cabc587e2e90760421dfbe7bd3b41b348fa3bd294e`。所有计数来自这个 67-KOI 版本。[输入文件和来源哈希](../data/catalog/release67/release.json) · [逐 KOI 审计](../results/population_pilot/target_audit.csv) · [逐宿主审计](../results/population_pilot/hosts.csv)

| 轨道信息来源 | KOI | 宿主 | 处理 |
|---|---:|---:|---|
| Shabram 的凌星／次食拟合 | 37 | 37 | 在原 h、k 坐标保留测量及双侧误差。原分析共用了 Kepler 光变和几何，分量相关性未知。 |
| Coughlin & López-Morales 的 CLM 偏心解 | 6 | 6 | 历史条件模型。1 和 196 有既往独立轨道审计。196 本次主比较用原始 RV 与发表次食中点，另跑 CLM。 |
| 潮汐类别 | 6 | 6 | 偏心率指数分布，均值 0.00796。由类别信息提供约束。 |
| 紧凑多行星类别 | 18 | 9 | 偏心率 Rayleigh 尺度 0.049。每颗行星分别采样，共享宿主密度与临边昏暗。 |

Shabram 等使用主凌星、次食的时刻和持续时间。各论文数据时段、与本批的曝光重叠以及原联合后验协方差需要在高敏感目标上逐项追溯。当前分类足以识别证据来源，不能把 43 项摘要一概视为 43 组独立轨道测量。[Shabram 等](https://doi.org/10.3847/0004-637X/820/2/93) · [Coughlin & López-Morales](https://arxiv.org/abs/1112.1021) · [Sandford & Kipping](https://arxiv.org/abs/1710.07293) · [KOI-196 原始证据](koi196_orbital_evidence.md)

**观测。** 实际所选 cadence 为 41 个 LC 和 26 个 SC，共 19,574 个已使用的事件、3,412,937 条 FLAG=0 的逐 KOI 通量记录。重叠系统可能在两张表中列出相同曝光。逐目标核对了 KIC、实际使用的 EPOCH 集合，以及 TIME−DT = T₀ + EPOCH × P。TIME 为 BKJD 天，DT 为天，目录时长为小时，FLUX_DET 和 FLUX_DET_ERR 为归一化通量。FLAG 的 1、2、4 位分别表示凌星外离群点、折叠后凌星内向上离群点、伴随凌星窗。光度表已完成单次去趋势，误差列未传播基线的全部不确定性。保留档案给出的各季度清单、实际事件跨度、最大事件间隔、每种 FLAG 值的点数与相位覆盖。上游剔除曝光的原始 SAP_QUALITY 无法由本成品重建。[预处理和掩膜审计](dataset_integration.md)

**拟合前的噪声预警。** 对保留的凌星外点计算 (F−1)/σ 的标准差，以及同一事件中间隔小于 1.5 个 cadence 的相邻点相关。冻结阈值为标准差超出 [0.8,1.2] 或 |lag 1|>0.10。全观测审计触发 30/41 个 LC、0/26 个 SC，按 KIC 去重共 26/58 颗。LC 的 lag 1 范围为 −0.329 至 −0.014。稀疏取样和已拟合局部多项式都可能产生负相关，不能把这个数解释成有恒星红噪声的比例。试点独立使用最早时间块、实际分析窗内的诊断，缺少相邻点时标记无法判断。个例的未建模伴随凌星、季度漂移和非稳态噪声仍可能逃过此筛选。

**污染和外部参考。** 18/58 颗有 Furlan 主星宿主半径修正，其他目标的单位宿主光份额表示条件假设。14/58 颗的目录 LC 最小 CROWDSAP 低于 0.97。目录缺项不代表深成像未检出伴星。Gaia DR3 等时线密度在 52/58 颗有值，原有 RUWE、视差、邻星、孔径及成像筛选后，24/58 颗适合严格外部对照。4 颗有 Huber 星震标尺。模型文件与采样接口均不含 Gaia 或星震密度。目录状态为 54 个 CONFIRMED、13 个 CANDIDATE，采用既有归档快照。[Furlan 表 9](https://doi.org/10.3847/1538-3881/153/2/71) · [Gaia 原表及哈希](../results/stellar_validation/gaia_provenance.json) · [外部筛选规则](seismic_gaia_validation.md)

**筛选和文件约定。** SNR 有两列，分别为发布文件的选定 cadence SNR，以及从凌星中心通量差和正式误差计算的白噪声近似。后者忽略时间协方差。photometric_density_proxy 以圆轨道、中心穿越、小行星和短时长近似从 P 与 T₁₄ 得到，单位 kg/m³，只用于描述选样跨度。目录 b 和这个代理都不得作为独立密度证据。每个 KIC 有一个 JSON，记录全部 KOI、时长、周期、历元、h/k 双侧误差或类别尺度、主星成像修正和协议。源文件提供清单与选定结果，未重新下载观测。[58 份配置](../results/population_pilot/config/) · [冻结的试点规则](../results/population_pilot/protocol.md)
