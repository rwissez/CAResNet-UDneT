# 数学一致性与代码映射深度审计（`02_MATHEMATICAL_CODE_AUDIT.md`）

> **核心规范**：逐模块建立 `数学定义 → 源码文件 → 函数/类 → 张量输入/输出 → 实验证据 → 科学结论` 对应关系，并对 `025`、`026`、`027` 逐一拆解关键瓶颈机制。

---

## 1. Branch 025（不确定性建模与层次传播）数学—代码审计

### 1.1 全链路映射表

| 数学机制 | 源码文件 & 类/函数 | 张量输入/输出 | 参数量 | 实验证据 & 结论 |
|---|---|---|---|---|
| **MC Dropout 结构微调** $p_{\text{s2}}=0.10, p_{\text{s3}}=0.15, p_{\text{fc}}=0.20$ | `025/mc_caresnet.py`: `MCCAResNet`, `train_mc_caresnet`, `mc_predict`；复用 `enable_mc_dropout` | `x [B,1,4096]` → `fmap [B,192,64]` → `p_samples [M=30, N, 5]` | 总 `201,903`；`A1` 可训 `183,083` | **`INDEPENDENTLY VERIFIED`** (`025/tests/test_025.py`)：`ChannelNorm (LayerNorm)` 保持 `.eval()`，Dropout 掩码在 $M=30$ 抽样中生效。`M` 收敛性（`fold 0` `U_epi,W` 均值：`0.0745→0.0802→0.0842→0.0865` @ `M=10/20/30/50`，`SUPPORTED BY EXISTING LOGS`）。 |
| **Categorical ScaleHead**（Gaussian / Laplace 潜变量 logit 采样） | `025/scale_head.py`: `CategoricalScaleHead`, `mc_softmax_nll`, `nested_mc_predict` | `fmap [B,192,64]` → `GAP` → `eta [B,5]` clamped `[-8, 4]` → `pi [B,S=16,5]` | `1,349` | **`SUPPORTED BY EXISTING LOGS`**：虽可微分且无尺度塌缩，但与 `U_epi,W` Spearman 相关性高达 `0.9924` (`B1`) / `0.9892` (`B2`)，未实现独立数据噪声分离。 |
| **Physics Laplace 后验 & IQR 抖动** $H = X^\top W X + \frac{1}{C}I$ | `025/physics_laplace.py`: `PhysicsLaplaceModel` | `u_p [N,60]` → `p_samples [M,N,5]`, `q_wb_samples [M,N]`, `u_alea_p [N]` | `P: 305`, `WB: 61` | **`INDEPENDENTLY VERIFIED`**：Cholesky 逆矩阵最小特征值 `min_eig = 1.5821 > 0`（严格正定）；`zero_cov` 退化检查与点估计 `024/E2b` 精确一致（`< 1e-12`）。 |
| **联合层次传播** $p_{\text{E2b}}^{(m)} = \Phi_{\text{E2b}}(p_W^{(m)}, p_P^{(m)}, q_{\text{wb}}^{(m)})$ | `025/hierarchical_propagation.py`: `propagate_joint_hierarchical` | `[M,N,5],[M,N]` → `p_hier_samples [M,N,5]`, `U_epi_hier`, `Delta_inter` | `0`（解析路由） | **`INDEPENDENTLY VERIFIED`**：每样本均满足单纯形约束，保留了 $\text{Cov}(g_{14}, q_{\text{wb}}) \neq 0$；实际测量交互方差均值 `Delta_inter ≈ -3.3e-5 ~ -2.9e-4`（幅度微弱，`SUPPORTED BY EXISTING LOGS`）。 |
| **零初始化有界 3 轴残差精修器** | `025/uncertainty_refiner.py`: `UncertaintyRefiner`, `train_uncertainty_refiner` | `ell [N,5], u [N,7]` → `delta [N,3]` → `p_ref [N,5]` | `347` | **`SUPPORTED BY EXISTING LOGS`**：通过 `source_oof` 门控（NLL `0.1404→0.1400`, `bh 115→110`），但在 `test`（`-0.14%` Acc）与 `test_ood`（`-0.07%` Acc）几乎无效，复杂度回报不足。 |
| **同抽样记录聚合 + 3 路 Agent** | `025/agent_decision_025.py`: `aggregate_record_same_draw`, `decide_record_3way_025` | `[M, N_r, 5]` → `P_r^(m) [M,5]`, `U_epi_r`, 3 路决策 | `calib` 5 阈值 | **`INDEPENDENTLY VERIFIED`**：正确解决窗口间 300 次平均湮灭认知方差的问题；但 `physics_reassess` 分支在 `025` 中未实际执行后端物理重计算。 |

### 1.2 `ScaleHead` 可辨识性深度分析（为何 $\rho = 0.9924$？）

1. **单标签监督下的理论不可辨识性根源**：每条训练窗只有单个硬标签 $y_i \in \{0,\dots,4\}$，没有任何“同输入多次重复标注分歧”或“已知标注噪声分布”。在这类数据下，$-\log(\frac{1}{S}\sum_s \text{softmax}(\mu + \sigma \epsilon^{(s)})_y)$ 的最优解只要把所有错分风险区（无论源自样本模糊还是模型外推）都调大 $\sigma$ 就能降低 NLL 惩罚。
2. **结构共线性放大了统计冗余**：`ScaleHead` 读取与主分类头相同的 `stage3` 输出特征图 `F [B, 192, 64]`，而主路已经带有 `Dropout1d(0.15)`。每当输入特征处于模糊决策边界或 OOD 激活区域时，特征通道扰动既拉高了跨 MC 样本的 `U_epi,W`，同时也把 `GAP(F)` 推向促使 `ScaleHead` 输出更大 `logvar_W` 的区域，进而出现 **`025-B1` $\rho = 0.9924$、`025-B2` $\rho = 0.9892$**。
3. **是否发生尺度塌缩？**：否，初始化 bias `-3.0`（`exp(-1.5) ≈ 0.223`）未被锁死在 `-8.0`，错误检测 AUROC 达 `0.8921` (`source_oof`) / `0.8253` (`test`)。但这恰恰说明 **`ScaleHead` 学会的是与 `U_epi,W` 高度共线的“综合预测困难度”，而非独立的偶然噪声（`SUPPORTED BY EXISTING LOGS`）**。
4. **验证分离所需的控制实验（`REQUIRES ADDITIONAL EXPERIMENTS`）**：必须设计**控制输入噪声注入 vs 未见工况偏移**正交双轴实验（如在源域测试窗人为叠加不同 SNR 高斯/冲击噪声观察 `U_alea,W` 是否单调抬升而 `U_epi,W` 基本稳定，同时在干净未见负载上观察 `U_epi,W` 抬升而 `U_alea,W` 稳定），否则不能声称已分离认知与偶然不确定性。

### 1.3 `025-C1` / `025-C2` 真实增益来源与熵/MSP 对比审计

- **现象**：`024/E2b` 在 `test_ood` 为 `88.53%` (`Healthy 85.50%, NLL 0.3556`)，`025-C1` 达到 `90.37%` (`Healthy 95.00%, NLL 0.2838`)，`test` 从 `87.27%` 升至 `88.67%` (`File 4/5 → 5/5`)。
- **未解耦混杂因素**：对比 `024_W_only` (`test 64.87%, OOD 55.97%`) 与 `025_A1_W_partial` (`test 67.53%, OOD 61.60%`)，`A1` 微调后的单分支 `W` 本身在 `test` 和 `test_ood` 上就高出 `2.66%` 和 `5.63%`（尤其是 `test_ood` `Healthy 63.67% vs 54.00%`, `Broken 48.00% vs 29.50%`）。**`025` 未设置确定性单次前向对照（微调后闭关闭 Dropout + 点估计 P/WB）**，因此无法判定 `025-C1` 超过 `024/E2b` 主要归功于 `A1` 对 `W` 的再微调与较低 $T_{\text{post}}=1.5441$，还是 MC 概率平均（`REQUIRES ADDITIONAL EXPERIMENTS`）。
- **层次不确定性 vs 简单不确定性基线**（`SUPPORTED BY EXISTING LOGS`，引自 `025/outputs/run_300win/RESULTS.md` L88–95）：
  - **窗口级错分排序**：在 `test` 与 `test_ood` 上，最简单的 **`1 - max p`**（`AUROC 0.9233 / 0.9134`, `AURC 0.01564 / 0.01383`）与 **总熵 $H(\bar{p})$**（`0.9191 / 0.9117`）均优于 **`U_epi,hier`**（`0.8916 / 0.8670`）。原因很清晰：`1 - max p` 同时对“模型跨工况认知发散”和“{broken, wear} 类内固有边界混淆”敏感，而 `U_epi,hier` 剥离了类内对称混叠。
  - **操作决策价值**：尽管单标量排序不如 `1 - max p`，**分拆的 `U_epi,W` vs `U_epi,P`** 在 `025-D` 中精准把 `N2_30, N2_35, B2_30, B2_35` 识别为“波形不确定性越限 (`0.183–0.223 > 0.0668`) 而物理分支低不确定 (`0.039–0.081 <= 0.219`)”，实现了结构化的分支诊断归因。
- **`025-C2` 精修器收益审计**：在 `test` 上 `Acc 88.67% → 88.53%`、`NLL 0.3031 → 0.3039`、`Wear 52.33% → 51.67%`，仅 `broken_harm` 微降 `16 → 15`；在 `test_ood` 上 `Acc 90.37% → 90.30%`、`NLL 0.2838 → 0.2845`。结论：`347` 参数残差精修器几乎只对概率锐度做微扰，**不足以证明其复杂度正当性**，建议移至消融对照组，保留纯 `025-C1` 即可。

---

## 2. Branch 026（对齐、校准与 16 转重评估）数学—代码审计

### 2.1 全链路映射表

| 数学机制 | 源码文件 & 类/函数 | 张量输入/输出 | 实验证据 & 结论 |
|---|---|---|---|
| **平方 RMS 能量比特征 `v_wb`** | `026/alignment_026.py`: `extract_spectral_energy_ratios` | `u_raw [B,60]` → `v_wb [B,30]` | **`INDEPENDENTLY VERIFIED`**：满足渐近增益不变性 bound（`test_asymptotic_gain_invariance` 通过），但单独与 `u_p` 配合在源域外未克服 `wear` 召回下降。 |
| **均值平移等距对齐** $\tilde{u}_p = u_p - \alpha(\hat{\mu}_2 - \mu_1)$ | `026/alignment_026.py`: `MeanAligner` | `u_p [B,60]` → `u_p_tilde [B,60]`, `d_align [B]` | **`INDEPENDENTLY VERIFIED`**：严格保持域内欧氏距离等距；但目标条件退化（`test 87.27% → 80.40%`）。 |
| **层次条件 `{1, 4}` 校准** $\tilde{q}_{\text{wear}}=\sigma(\tau_{\text{wb}}\ell_{\text{wb}}+b_{\text{wb}})$ | `026/calibration_026.py`: `HierarchicalWBCalibrator` | `q_wear [B], w_prob, p_prob` → `p_hier [B,5]` → `p_cal [B,5]` | **`INDEPENDENTLY VERIFIED`**：严格全局凸；$g_{14}$ 与 $g_2$ 组质量精确守恒（`drift < 1e-11`）；强正偏置 $b_{\text{wb}}=+3.5747$ 引发过拟合移动阈值副作用。 |
| **全局 5 类二次正则 BCTS（对照）** | `026/calibration_026.py`: `QuadraticRegBCTS` | `p_e2b [B,5]` → `p_bcts [B,5]` ($\tau \in [0.1,4.0], \sum b=0$) | **`INDEPENDENTLY VERIFIED`**：SLSQP 收敛于唯一全局最优点；在 `test_ood` 上因跨组自由偏置导致 `missing_tooth` 召回骤降至 `26.33%`。 |
| **偏移调制温度** $T_{\text{eff}}(d_{\text{align}})$ | `026/calibration_026.py`: `apply_shift_mod_temperature` | 有界 $\log(p+\epsilon)$ → `p_cal [B,5]` | **`INDEPENDENTLY VERIFIED`**：完美印证理论警报—$\beta>0$ 使正常偏移 `healthy` 的期望接受成本 $E_{\text{accept}}(0)$ 严格升高（`test: 0.8949→0.9130`）。 |
| **16 转角度域物理重评估** ($0.0625\text{X}$) | `026/reassess_16rev.py`: `extract_16rev_from_mat`, `decide_record_priority` | 原 `.MAT` 24 段 16 转信号 → `P_r^(16) [5]` | **`INDEPENDENTLY VERIFIED`**：真正访问更长连续窗口实现 $2\times$ 阶次分辨率；无目标标签泄漏，但受制于加载其上的 `b_wb=+3.5747` 校准器而在源域错判 3 个 `broken` 样本。 |

### 2.2 `026-A2/A3` 特征对齐为何在源域大涨而在目标工况恶化？

1. **源域 LOSO 有效性的本质假象**：在源域 4 转速（20/25/30/35 Hz）下，同类样本几乎只围绕同转速基线平移，因此均值对齐完美消除了源域内“转速导致的包络幅值整体变化”，把 `source_oof` 推向 `99.68%`（`broken_harm` 降至 `14`）。
2. **Condition 1 → Condition 2 类别非均匀平移的反作用（核心根因）**：`MeanAligner` 在未标记 `calib`（5 个文件均分 5 类）上计算的全局平移向量 $\hat{\mu}_2 - \mu_1 = \frac{1}{5}\sum_{c=0}^4 \Delta\mu_c$ 模长约 `3.091`。然而不同类别在 Condition 1→2 下的真实偏移向量差异悬殊（`INDEPENDENTLY VERIFIED`）：
   - `healthy` 偏移模长 `6.867`（与均值偏移余弦 `0.765`）；`wear` 偏移 `3.444`（余弦 `0.531`）；而 `broken` 偏移仅 `1.748`（与均值偏移几乎正交，余弦仅 `0.079`！）。
   - 用平均向量减掉所有目标样本，相当于把原本几乎不移动的 `broken`（`1.748`）往 `healthy`/`wear` 反方向强行推偏了近 `3.0` 单位，反而打破了部分边界结构；同时对 `calib`（`n_eff=5` 文件）求协方差（`026-A3`）只能对齐 Ledoit-Wolf 收缩后的高偏估计，进一步引入 `test_ood` 上 `root_crack`（`81.33%`）与 `missing_tooth`（`90.83%`）噪声。

### 2.3 `026-B1` 的 `wear` 召回暴涨深度拆解：表征改进 vs 边界移动

本轮审计脚本在 `features_300` 上独立计算了 `{1: broken, 4: wear}` 内部子集的 **ROC-AUC、PR-AUC 与各类 $q_{\text{wear}}$ 均值**（`INDEPENDENTLY VERIFIED`）：

| 评估集 | 指标 | 冻结 `024 WB` | `026-A2`（对齐后） | `026-B1`（层次校准后） |
|---|---|---:|---:|---:|
| **`calib` (`600` 窗)** | `{1,4}` ROC-AUC / PR-AUC | **0.9985 / 0.9984** | 0.9802 / 0.9773 | 0.9802 / — |
| | `broken` / `wear` 均分 `q_wear` | `0.0001` / `0.2021` | `0.0003` / `0.0768` | **`0.1325` / `0.7960`** |
| **`test` (`600` 窗)** | `{1,4}` ROC-AUC / PR-AUC | **0.9998 / 0.9998** | 0.9875 / 0.9873 | 0.9875 / — |
| | `broken` / `wear` 均分 `q_wear` | `0.0006` / `0.4908` | `0.0006` / `0.1776` | **`0.3250` / `0.8866`** |
| **`test_ood` (`1200` 窗)** | `{1,4}` ROC-AUC / PR-AUC | **0.9996 / 0.9996** | 0.9670 / 0.9710 | 0.9670 / — |
| | `broken` / `wear` 均分 `q_wear` | `0.0018` / `0.5909` | `0.0012` / `0.3212` | **`0.3877` / `0.8929`** |

**决定性科学结论（`INDEPENDENTLY VERIFIED`）**：
1. 冻结 `024 WB` 在目标工况下其实已经近乎完美线性可分（**`ROC-AUC = 0.9996–0.9998`**），不存在“特征完全重叠无法区分 `wear` 与 `broken`”的底层表征失败。
2. `024/E2b` 漏检 `wear`（召回仅 `47.33%–60.67%`）是因为跨越工况后，真实 `wear` 窗的 `q_wear` 后验均值下移到了 `0.49–0.59`（接近 `0.5` 分界线），而 `broken` 保持在 `0.0006–0.0018`。
3. `026-B1` **并未改善特征可分性**（相反，因基于 `026-A2` 对齐特征，ROC-AUC 略降至 `0.9875 / 0.9670`）；其 `wear` 召回暴涨至 `99.67%` / `98.00%` **100% 源于 `calib` 上仅用 1 对文件（`B2_20` 与 `W2_20`）和弱正则 `lam=0.01` 拟合出了强正对数几率偏置 `b_wb = +3.5747` 与压缩斜率 `tau_wb = 0.4180`**，直接将 `broken` 均分概率也拉高到 `0.325–0.388`，从而在换取高 `wear` 召回的同时导致 `broken_harm` 暴涨（`test`: `17 → 77`; `test_ood`: `19 → 197`; `source_oof`: `103 → 507`）！

### 2.4 16 转物理重评估审计（`026/reassess_16rev.py`）

- **真实信息增量核实**：该模块并非用老数据原地重算——它调用 `.MAT` 原文件，按 `n_needed = ceil(16 * 48000 / speed)` 读取约 `21,942–38,400` 连续点（较原 8 转加倍，约为单条 4096 点波形窗长的 5.4–9.4 倍），将频率阶次半窗宽度从 `0.125X` 锐化到 **`0.0625X`**（刚好比 `0.21875X` 载波边带间距小 $3.5\times$），且全程未使用目标标签（无泄漏）。
- **推理延迟与效果局限**：每条记录提取 24 段 `16-rev` FFT+Hilbert 特征在 CPU 上仅需约 ~0.1–0.2s，工程可行性极强；**实际失利原因不在 `16-rev` 信号本身**，而在于 `run_026.py` 将 `16-rev` 特征直接喂给了被 `b_wb = +3.5747` 严重偏斜的 `026-B1` 校准器，结果把 `source_oof` 中原本仅边际怀疑的 `B1_25, B1_30, B1_35` 推过了 `0.15` 边界差而错收。

---

## 3. Branch 027（专门化分类头与物理分层融合）审计

- **代码实现与设计一致性**：`waveform_heads.py`（`attn: 6,979`, `gap_gmp: 1,538`, `flatten: 49,154`, `gap: 770` 参数）、`physics_specialized.py`（`fit_coarse`, `fit_tooth3`, `fit_two_stage`）、`hierarchical_fusion.py`（`fuse_soft`, `fuse_hard`）与 `MATHEMATICAL_DERIVATION.md` 精确匹配；逐折检查点路径在 `train_waveform.py` 与 `finetune_waveform.py` 中也严格核对了 `manifest.json` 防止折内泄露（`INDEPENDENTLY VERIFIED`）。
- **已验证部分（`027-A`）与未完成部分（`B–E`）**：
  - `027-A` 证明在**不更新骨干**的情况下，仅 `1,538` 参数的 `gap_gmp` 头即可将 `Group 2`（`healthy` vs `root_crack`）的跨工况准确率从冻结 5 分类头 `W` 的大幅掉点恢复至 **`calib 96.33%`、`test 100.0%`、`test_ood 99.50%`**（`INDEPENDENTLY VERIFIED`）。但受限于测试集仅 `2` 个文件、OOD 仅 `4` 个文件，该结果样本基数极小。
  - 策略 `B_last` 仅完成 `source_oof`，`B_full / C / D / E` 因 CUDA 初始化崩溃均未产生正式模型或融合指标。因此在尚未完成 `027-D/E` 之前，**无法评估其 `P_tooth3` 是否真能同时提升 `wear` 与 `broken`**，亦不应提前把 `027` 并入 `025`/`026`。
- **计算与参数代价**：`B_full` / `C` 策略需训 `12.3 万–23.2 万` 参数且用 `batch_size=4` 原始长波形微调，每策略 × 5 折在 GPU/CPU 上耗时远高于 `026`（数秒凸优化）与 `027-A`（数秒特征头训练）。
