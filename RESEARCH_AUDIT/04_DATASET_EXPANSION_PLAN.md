# 公开齿轮箱数据集扩充调查与集成方案（`04_DATASET_EXPANSION_PLAN.md`）

> **信息核查声明**：本报告所列外部数据集规格来自本轮实时网络检索与公开官方仓库/论文描述，同时严格对照本工作区现有 `data/wt_planetary` 实测元数据。对于尚未在本地下载解压的外部仓库，文中已标明需下载后进一步核验文件级独立性。

---

## 1. 公开齿轮故障数据集详细核查与对比

| 数据集名称 | 官方来源 / 公开仓库 | 齿轮故障类别与几何类型 | 独立记录规模与工况维度 | 采样率与通道 | 转速/物理参数可得性 | 下载可得性 | 对本研究的兼容性评级 |
|---|---|---|---|---|---|---|---|
| **1. WT-Planetary 完整 8 转速库**（本课题同源扩展） | 北工大/北交大 Dongdong Liu 团队；GitHub: `Liudd-BJUT/WT-planetary-gearbox-dataset`（另见 Figshare / MDPI 2078-2489 关联发布） | 行星齿轮箱太阳轮（$Z_s=28, Z_p=36, Z_r=100, 4$ 行星轮）：**Healthy, Broken, Missing Tooth, Root Crack, Wear**（5 类完全匹配） | 官方含 **8 档转速 (`20, 25, 30, 35, 40, 45, 50, 55 Hz`)**；本地仅存 `20–35 Hz` 40 文件，尚缺 **`40–55 Hz`** | `48,000 Hz`，多通道振动 + 编码器/转速通道（本地 4 通道 `.MAT`，约 300s/文件） | 精确恒定/已知转速 + 太阳轮特征阶次 **`3.125X`** 与行星架 **`0.21875X`** 完全相同 | **公开可下**（GitHub / 关联公开存储） | **`[1] 与当前五分类任务直接兼容` + `[6] 新增真未知高频外推独立测试集`** |
| **2. MCC5-THU Gearbox Benchmark**（清华自动化系 & 中冶五建，2024） | GitHub: `liuzy0708/MCC5-THU-Gearbox-Benchmark-Datasets`；Mendeley Data / IEEE Dataport | **两级平行轴齿轮箱**（中间轴 36 齿靶轮）：含 **Healthy, Tooth Crack (root crack), Gear Wear, Missing Teeth, Broken Teeth, Pitting** 及多严重度、轴承复合故障 | 共 **`240` 组 60 秒 CSV 序列**；覆盖稳态、**变速、变负载**、过渡态与未知工况 | **`12,800 Hz`**；8 列/CSV（驱动端三轴 XYZ + 中间轴轴承座三轴 XYZ + **键相转速脉冲** + **输入轴扭矩**） | **含真实键相转速与扭矩**！因属平行轴而非行星轮系，须用其自身齿比替换 `FAULT_ORDER` 重算阶次 | **公开可下**（Mendeley / GitHub 指引） | **`[2] 剔除复合故障与点蚀后可直接映射 5 类` + `[5] 变载/变速域适应` + `[6] 跨台架外部独立验证`** |
| **3. SEU Gearbox Dataset**（东南大学 DDS 动力学模拟器） | GitHub 索引 `CHAOZHAO-1/Machine-Fault-Dataset` 及多篇开源镜象（Southeast University Gearbox） | 行星/平行齿轮箱：**Healthy, Chipped (崩齿), Miss (缺齿), Root (齿根裂纹), Surface (齿面磨损)**（另含 5 类轴承子集） | 每类至少 `2` 种经典速度-负载组合（`20Hz-0V`, `30Hz-2V`），CSV 多通道长时间序列 | 公开仓库常标注较高采样率多通道（电机+行星箱 XYZ 等 `8` 列；具体 Fs 需下载核验标头） | 无直接内置独立高频编码器通道，需由标称 20/30 Hz 转速计算；`Chipped ≈ Broken`, `Surface ≈ Wear` | **公开可下**（Kaggle / GitHub 镜像） | **`[2] 经过物理标签映射后兼容 5 类` + `[6] 跨设备外部测试`** |
| **4. PHM 2009 Data Challenge Dataset** | NASA / PHM Society / SpectraQuest（Kaggle 公开镜像：`Gearbox Fault Detection Dataset, PHM 2009`） | **工业两级行星/螺旋+直齿齿轮箱**（输入轴 16/48 齿等，Helical & Spur 两套配置）：Healthy、Chipped tooth（崩齿）、Missing/Broken 等及轴承复合故障 | `5` 种轴转速（`30, 35, 40, 45, 50 Hz`）× `2` 种负载（`Low, High`）× 每次多次重复独立运行（Spur `8` 类 + Helical `6` 类） | **`66,666.7 Hz`**（200 kHz / 3），3 通道：输入/输出加速度计 + **每转脉冲转速计（Tachometer）** | **自带硬件转速计脉冲信号**，极适合角度域重采样（`angle_time`），但需重算对应的传动比特征阶次 | **公开可下**（Kaggle / NASA PHM） | **`[3] 部分类别验证（缺典型均匀磨损独立标签）` + `[4] 预训练` + `[6] 跨台架/跨负载重采样测试`** |
| **5. HUST Gearbox / Transmission Datasets**（华中科技大学） | GitHub: `CHAOZHAO-1/HUSTgearbox` 与 `CHAOZHAO-1/HUSTTransmissionsystem-dataset` | 齿轮与传动系统故障（含断齿、裂纹、磨损、健康等，随具体子集而定） | 多达 **`30` 种稳态与时变转速工况**（重点服务跨转速域泛化） | 公开 CSV/MAT 多通道振动（具体 Fs 及完整标签映射需克隆仓库脚本确认） | 时变转速与跨转速域转移特性显著 | **公开可下**（GitHub） | **`[3]/[5]` 适用于跨时变转速域泛化研究** |

---

## 2. 物理特征与建模管道的跨数据集可迁移性技术审计

不能简单“把几个数据集拼在一起训练 CAResNet”，原因在于以下四个底层物理差异必须显式处理：

1. **特征阶次（`FAULT_ORDER` / `CARRIER_ORDER`）是“几何绑定”的**：
   - `012/physical.py` 目前硬编码了 BJTU 行星齿轮箱太阳轮故障阶次 `FAULT_ORDER = 3.125`（来源：$\frac{Z_r}{Z_s + Z_r} \cdot N_{\text{planet}} = \frac{100}{128}\times 4 = 3.125$）与行星架阶次 `CARRIER_ORDER = 0.21875`。
   - 迁移到 **`MCC5-THU`**（两级平行轴，中间轴 36 齿）或 **`PHM 2009`** 时，故障在角度域将出现在该轴对应的 **$1\times$ 转频或啮合阶次及其边带**（而非 `3.125X`）。**解决策略**：在特征提取器中将 `gear_kinematics(fault_order, carrier_order, mesh_order)` 参数化传入，同时补充不依赖于特定齿数的**无量纲频带能量分布与调制边带比**。
2. **采样率与共振频带（`BANDS`）不通用**：
   - 本项目 `012/physical.py` 用 `48 kHz` 及 `(400–1300, 1300–3700, 3700–6300) Hz` 频带（最高 `6.3 kHz < fs/2`）。
   - **`MCC5-THU`** 采样率为 **`12,800 Hz`**（Nyquist = **`6,400 Hz`**），恰好勉强覆盖 `3700–6300 Hz` 但极为贴近 Nyquist 截止区（`sosfiltfilt` 易接近临界阻带！），需将上带上限微调为 `6,000 Hz` 或统一把 `WT-Planetary` 降采样对比验证。
   - **`PHM 2009`** 采样率为 `66.67 kHz`，可直接降采样至 `48 kHz` 或以抗混叠重采样统一为标准化波形长度对应物理转数窗（如固定包含 `K` 转而非固定 `4096` 采样点）。
3. **角度域重采样与变转速适应性**：
   - 本项目所有样本目前依赖人工标注的标称恒定转速 `speed` 做线性 `angle_time` 插值。**`MCC5-THU`** 与 **`PHM 2009`** 均自带真实键相/Tachometer 通道，可直接从键相提取瞬时角位置 $\theta(t)$ 实现真正的**变转速阶次跟踪（Computed Order Tracking, COT）**。
4. **“每类仅 1 个齿轮试件”问题如何根本缓解？**：
   - 相比把 `SEU` 或 `PHM09` 混入同一 5 类训练集，**`MCC5-THU`（含不同损伤严重度+多负载/转速）** 与 **完整 8 速 `WT-Planetary`** 搭配使用更有研究纵深：前者解决“单一太阳轮试件与两种固定稳态负载”死结，后者无须更改几何结构就能提供真正未曝光的高频转速与多试段独立测试集。

---

## 3. 优先级推荐的数据扩充与整合路线

1. **第一优先级（立刻可执行、零几何冲突）**：补充下载 **`WT-Planetary` 官方全量仓中的 `40, 45, 50, 55 Hz` 文件**，与现有 Condition 1/2 中抽样的保留转速重组，构建真正的**未曾曝光的新鲜独立测试/确认集**，彻底解决现有 `test/test_ood` 反复过拟合问题；同时利用 **`data/wt_planetary` 第 3、4 通道**及未使用的 `91.7%` 时段检验记录内窗数上限（`Data-A`）。
2. **第二优先级（跨设备+多严重度外部确证核心库）**：引入 **`MCC5-THU`（提取纯单一故障子集：`Healthy, Tooth Crack, Wear, Missing, Broken`）**，通过基于键相脉冲的阶次重采样与按机器齿比参数化后的物理特征提取器，进行**严苛的外部跨台架 + 跨负载验证（`Data-F`）**。
3. **第三优先级（特定研究假设验证）**：将 **`SEU Gearbox`** 作为无监督/半监督域适应与“跨台架零微调物理特征泛化”对照，将 **`PHM 2009`** 用于多转速/双负载变载下的 `broken / missing` 物理可解释性跨设备检查（暂不强行捏造不存在的 `wear` 标签）。
