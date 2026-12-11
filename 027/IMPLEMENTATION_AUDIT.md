# 027 设计—实现审计

依据：`DESIGN.md` 中的修订表确定当前方案；`MATHEMATICAL_DERIVATION.md` 给出概率与损失定义；`ARCHITECTURE.md` 给出张量形状；`EXPERIMENT_PLAN.md` 给出 A–E 顺序；`IMPLEMENTATION_PLAN.md` 给出文件边界。根目录分支对照仅用于定位。旧实现的全源域缓存训练路径违反 LOSO，必须由逐折检查点重算特征替代。

| 设计要求 | 数学定义 | 代码 | 接口及输入输出 | 审计状态 | 验证 |
|---|---|---|---|---|---|
| 四波形头 | `[B,192,64]→[B,2]` | `waveform_heads.py` | `HEADS` | 已实现 | 形状、注意力归一 |
| 冻结/微调/多任务 | CE2；CE5+λCE2 | `waveform_heads.py`, `train_waveform.py`, `finetune_waveform.py` | `configure_trainable`, `fit` | 已接入；待真实 A/B/C 冒烟 | 梯度与参数掩码 |
| 物理粗分类 | P(G1|x_p) | `physics_specialized.py` | `fit_coarse` | 已实现 | 类别映射 |
| 物理三分类和二阶段 | P(y|G1,x_p) | `physics_specialized.py` | `fit_tooth3`, `fit_two_stage` | 已实现 | 条件概率 |
| 软/硬融合 | `g1*q3`, `(1-g1)*q2` | `hierarchical_fusion.py` | `fuse_soft`, `fuse_hard` | 已实现 | 单纯形、分组质量 |
| 融合后校准 | `softmax(log p/T)` | 冻结 `024/routing_factorized.py`，`run_027.py` | `fit_post_temperature`, `apply_temperature` | 已接入 | calib 标签隔离 |
| 数据与 LOSO | 四速度文件级留出 | `train_waveform.py`, `finetune_waveform.py` | `fold_feature_cache`, `run` | 逐折检查点路径已接入，待真实 A/B/C 冒烟 | 逐折 manifest |
| A–E 入口 | 源域选择，目标只读 | `run_027.py` | CLI | 已接入；D 真实特征运行通过，E 待 A 输出 | 冒烟和产物检查 |
| 分类、风险与决策指标 | 024 定义 | 冻结 `024/decision_024.py` | `evaluate_record_decisions` | 待连接 | 同批比较 |

只修改 `027/`。此前 `1 passed` 仅覆盖融合函数，不能代表训练系统完成。
