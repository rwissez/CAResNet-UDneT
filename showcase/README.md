# 答辩展示前端（showcase）

一个本地 Streamlit 应用，把 001–023 阶段的研究主线、presentation_materials 里定稿的
7 张图、以及一个**能真跑**的不确定性诊断示例串起来。

不需要下载 18 GB 的 WT-Planetary 原始数据，也不需要训练——**权重和示例信号都打包在仓库里**。

---

## 30 秒启动

```bash
python -m pip install -r showcase/requirements.txt
python showcase/run.py
```

打开 <http://localhost:8502>。

> 只需要 CPU。没有 GPU 也能跑，在线诊断一个文件约 2–3 秒。
> 局域网投屏/同学自己点：`python showcase/run.py --host 0.0.0.0`。

---

## 六个页面

| 页面 | 用途 | 建议时长 |
|---|---|---|
| **一页纸** | 问题 / 做法 / 结论 + 4 个关键数字 + 数据协议 + 6 分钟讲述稿 | 1.5 min |
| **研究路线** | 001→023 四段主线；负结果也标出来 | 1.5 min |
| **核心结果** | 021 的 W / P / 门控 / 路由四柱对比；7 张官方图；指标筛选；可讲/不可讲 | 2.5 min |
| **系统架构** | 最终系统流程图 + 模块表 + 与 UDNet 的关系 + 当前边界 | 1.5 min |
| **在线诊断** | 真跑一个 5 秒真实信号：逐窗概率、偶然/认知分解、拒判、JSON 导出 | 1.5 min |
| **答辩问答** | 12 个预设问题 + 口径（能讲/不能讲） | 备查 |

---

## 仓库里带了什么

```
showcase/
├── app.py                       # 六个页面
├── run.py                       # 启动器（查依赖、找空闲端口、自动补数据）
├── build_data.py                # presentation_materials + 0XX/README → data/defense.json
├── make_figs.py                 # 架构图（带排版自查）
├── requirements.txt
├── data/
│   ├── defense.json             # 从汇报材料解析出来的结构化内容
│   └── results.json             # 002 阶段 M0–M5 消融（历史口径，备用）
└── assets/
    ├── arch_final.png           # 最终系统架构图
    ├── arch_ud.png              # 单模型 CAResNet-UD（诊断页用）
    ├── charts/                  # 7 张官方图表（从 presentation_materials 拷入）
    ├── model/
    │   ├── caresnet_ud_m5_best.pt        # 5.7 MB 演示权重
    │   └── caresnet_ud_m5_metrics.json   # T=2.21、τ=0.911 等
    └── demo_data/               # 5 类各 1 段 5 秒真实信号（240k 点，48 kHz）
        ├── healthy__N1_35.npy
        ├── broken__B1_35.npy
        └── …
```

**权重哪来的**：`configs/wt_demo_ud.json` + `caresnet_ud_m5`，按 002 阶段报告同一划分
（工况 1 的 20/25 训练、30 校准、35 test，工况 2 的 20 OOD）在本机 GPU 上重训，
seed 0，test 65.4%，ECE 31.2% → 14.1%。它**不是**最终系统（最终是 021 的双分支 + 类路由），
只是用来演示不确定性分解与拒判链路。

**示例信号哪来的**：`data/wt_ud/test/<类别>/*.MAT` 的前 5 秒（ch0），转成 `.npy` 打包。
文件名里的类别就是真实标签，诊断页会拿它和你比对，会明确显示「判对 / 判错」。

---

## 重新生成

```bash
python showcase/build_data.py     # 汇报材料改了之后重跑
python showcase/make_figs.py      # 改架构图
```

`build_data.py` 只读 `presentation_materials/` 和 `0XX/README.md`，不改任何原始文件。
（图表已拷进 `assets/charts/`，所以**脱离主仓库单独拷走 showcase/ 也能跑**；
只有重跑 `build_data.py` 时才需要 `presentation_materials/`。）

---

## 常见问题

**端口被占用**：`run.py` 会自动换到下一个空闲端口，并打印实际地址。

**没装 torch / 装不上**：
只有「在线诊断」页需要。前五个页面照常演示；要开诊断就装 CPU 版：

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

**图表中文变方块**：装一个中文字体（Windows 自带微软雅黑；Linux 可
`apt install fonts-noto-cjk`），或在 `app.py` 顶部把 `font.sans-serif` 改成你机器上有的字体。

**`ModuleNotFoundError: No module named 'windgear.data'`**：
说明你 clone 的是修复前的版本。本仓库已把 `windgear/data/` 纳入跟踪；如果还报错，
检查 `.gitignore` 里是不是又出现了裸的 `data/`（它会把 Python 包一起吞掉，应写成 `/data/`）。

**`streamlit` 版本太老**：`pip install -U "streamlit>=1.36"`。本项目用了 `width="stretch"` 写法。

---

## 讲的时候的几条硬口径（前端里也写了）

1. 窗口不是独立样本，**统计单位是原始文件**；OOD 只有 10 条记录。
2. 25-file 协议和 40-file 协议**不能混比**：78.8% 是同工况 35 Hz test，64.9% 是跨工况 25 Hz。
3. 019 是**用了目标工况标签**的少样本适配，不是零样本。
4. 021 的 81.7% 是 24 窗口/文件的**探索性**结果，test/OOD 此前已查看。
5. 020 只证明 ch2 与名义转速一致（40/40，最大偏差 0.239%），**没有**证明角度域重采样有效。
