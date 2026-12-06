# 数据位置与清理说明

## 1. 已下载的真实数据（25 个原始记录）

- 路径：`data/wt_planetary/`
- 规模：25 个 `.MAT`，约 **10.97 GiB**（11,781,812,336 bytes）。
- 目录结构：`{healthy,broken,missing_tooth,root_crack,wear}/{1,2}/{N,B,M,R,W}{1,2}_{20,25,30,35}.MAT`
- 覆盖：
  - 工况 1：5 类 × 20/25/30/35，共 20 个文件（完整）；
  - 工况 2：5 类 × 20 r/s，共 5 个文件；
  - 工况 2 的 25/30/35 r/s 共 15 个文件**未下载**（按“少下载”要求）。
- 完整性：所有文件均通过 Git-LFS pointer 的 size + sha256 校验；文件名、类别由目录名决定。
- 完整性清单：`outputs/data_inventory.csv`（含 expected/present/size/partial）。
- 下载脚本：`scripts/fetch_wt_robust.py`（按 8 MB 分块、独立临时文件、可断点续跑）。
  - 继续补齐全部 40 个文件：`python scripts/fetch_wt_robust.py --all`
  - 只补工况 2 的 25/30/35：`python scripts/fetch_wt_robust.py --conditions 2 --speeds 25 30 35`

## 2. 文件级划分树（训练实际使用）

- 路径：`data/wt_5class/`
- 通过硬链接指向 `data/wt_planetary`，**不额外占用约 11 GB**；删除任一侧不会立刻释放磁盘块，
  只有两侧都删除后空间才回收。
- 划分（按原始记录文件，窗口绝不跨 split）：
  - `train`：工况 1，20/25 r/s，每类 2 文件，共 10 文件；
  - `calib`：工况 1，30 r/s，每类 1 文件，共 5 文件；
  - `test`：工况 1，35 r/s，每类 1 文件，共 5 文件（同工况、未见转速）；
  - `test_ood`：工况 2，20 r/s，每类 1 文件，共 5 文件（跨工况）。
- 文件级清单（含 source/size/sha256/inode）：`data/wt_5class/split_manifest.csv`
- 划分摘要：`data/wt_5class/split_summary.json`
- 隔离审计：`outputs/data_split_audit.json`（`no_file_crosses_splits=true`）

## 3. 如何删除 / 补充

```powershell
# 删除全部已下载原始数据与划分树（约 11 GB；建议确认 outputs 已备份）
Remove-Item data\wt_planetary -Recurse -Force
Remove-Item data\wt_5class -Recurse -Force
Remove-Item data\cache -Recurse -Force          # 窗口缓存，可由训练脚本重建

# 只删训练/缓存，保留原始记录
Remove-Item data\wt_5class -Recurse -Force
Remove-Item data\cache -Recurse -Force
```

补充数据后，重新运行 `scripts/make_ud_split.py` 会刷新 `data/wt_5class` 与清单；
默认 `ud25` 规则只使用“工况 1 全部转速 + 工况 2 20 r/s”，新增的工况 2 高转速文件会被忽略。
若要使用全量 40 文件，请改用 `configs/wt_split_5class.json` 的 speed-holdout 方案。
