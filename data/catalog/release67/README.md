# Chengnuo 筛选版 · 2026-12-04

| ZIP 中的目录 | 用途 | 已核实的范围 |
|---|---|---|
| ML要用的数据 | 本版主样本 | 67 个 KOI、58 个宿主。主 FITS、随附的 detrend.py 和 README。 |
| 单独分析的两个目标 | 团队肉眼筛选后保留的异常案例 | KOI-2925.01 的 LC 信号浅且进出凌星分辨率低；KOI-7430.01 的宿主归属和恒星变异值得单独建模。此分类本身不给出新的行星 disposition。 |
| 星震学基准目标 | 外部科学比较 | 星震 FITS 的 KOI-1.01、5.01、97.01、98.01 已包含在主样本。Berger 2023 / Gaia DR3 CSV 有 69 个目标行，其中 63 行有数值型 iso_rho；多行星系统按 KIC 共享恒星参考。 |

[版本清单](manifest.csv) 中每个 KOI 一行。字段 sample 表示 primary 或 reserved，seismic_benchmark 标识重叠的星震子集，gaia_dr3_density_available 标识外部表中有数值的模型密度，不构成独立性或质量认证。主样本的旧 pilot 先验范围审计按 KOI 和 KIC 匹配，14、21、29 个发表中位数分别越过密度、b、半径比范围，至少一项越界的是 42 个 KOI、34 个宿主。[逐目标先验审计](prior_coverage.csv)

KOI-97.01 的全部光度列、标记及事件行与 69-KOI 版逐列相符。新版 TARGETS 新增 CADENCE_RULE=fisher、SNR_LC 和 SNR_SC，其余对应的目标字段相同。当前单目标实验复用已核对的 98 段 SC 光变；星震和 Gaia 表没有进入训练、拟合或特征选择。[逐列核验](koi97_column_verification.csv) · [ZIP、各成员和旧 FITS 的 SHA-256](release.json)

