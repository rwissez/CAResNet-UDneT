"""批量数据质量检测。

输出三类东西（与项目文档约定一致）：
    dataset_manifest.csv  : 文件清单（类别/工况/划分/形状）
    quality_report.csv    : 逐文件、逐通道质量指标 + 异常标记
    *.png                 : 类别分布、波形抽样

注意：这里只做"标记"，不自动删除大振幅样本。故障冲击本身就会表现为
高峰值/高峭度，粗暴剔除会毁掉最有信息量的数据。
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from windgear.data.mat_io import load_signal

logger = logging.getLogger(__name__)


def _robust_spike_ratio(x: np.ndarray, k: float = 8.0) -> float:
    med = np.median(x)
    mad = np.median(np.abs(x - med)) + 1e-12
    return float(np.mean(np.abs(x - med) > k * 1.4826 * mad))


def _constant_ratio(x: np.ndarray) -> float:
    if x.size < 2:
        return 1.0
    return float(np.mean(np.diff(x) == 0.0))


def check_signal(x: np.ndarray, fs: Optional[float] = None,
                 window_length: int = 2048,
                 channels: Optional[Sequence[int]] = None) -> Dict[str, float]:
    """对 [C, T] 信号计算质量指标（通道取平均后输出汇总 + 每通道指标）。

    channels 给定时只检查这些通道——真实数据里键相/转速通道常常是脉冲串或
    量化台阶，按"全通道"判断会误报 near_constant。
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[None, :]
    if channels is not None:
        n_all = x.shape[0]
        idx = [c for c in channels if -n_all <= c < n_all]
        if idx:
            x = x[idx]
    n_ch, n = x.shape
    out: Dict[str, float] = {"n_channels": n_ch, "n_samples": n}
    if fs:
        out["duration_s"] = n / fs

    per_ch_kurt, per_ch_crest = [], []
    for c in range(n_ch):
        s = x[c]
        finite = np.isfinite(s)
        out[f"ch{c}_nan"] = float(np.sum(np.isnan(s)))
        out[f"ch{c}_inf"] = float(np.sum(np.isinf(s)))
        s_f = s[finite]
        if s_f.size == 0:
            continue
        mean = float(np.mean(s_f))
        std = float(np.std(s_f))
        rms = float(np.sqrt(np.mean(s_f ** 2)))
        peak = float(np.max(np.abs(s_f)))
        p2p = float(np.max(s_f) - np.min(s_f))
        from scipy.stats import kurtosis, skew
        kurt = float(kurtosis(s_f, fisher=True, bias=False)) if s_f.size > 3 else 0.0
        out[f"ch{c}_mean"] = mean
        out[f"ch{c}_std"] = std
        out[f"ch{c}_rms"] = rms
        out[f"ch{c}_peak"] = peak
        out[f"ch{c}_p2p"] = p2p
        out[f"ch{c}_crest"] = peak / (rms + 1e-12)
        out[f"ch{c}_kurtosis"] = kurt
        out[f"ch{c}_skewness"] = float(skew(s_f, bias=False)) if s_f.size > 2 else 0.0
        out[f"ch{c}_const_ratio"] = _constant_ratio(s_f)
        out[f"ch{c}_spike_ratio"] = _robust_spike_ratio(s_f)
        per_ch_kurt.append(kurt)
        per_ch_crest.append(peak / (rms + 1e-12))

    flags: List[str] = []
    if n < window_length:
        flags.append("too_short")
    if any(out.get(f"ch{c}_nan", 0) > 0 for c in range(n_ch)):
        flags.append("has_nan")
    if any(out.get(f"ch{c}_inf", 0) > 0 for c in range(n_ch)):
        flags.append("has_inf")
    if any(out.get(f"ch{c}_const_ratio", 0) > 0.5 for c in range(n_ch)):
        flags.append("near_constant")
    if any(out.get(f"ch{c}_std", 1) < 1e-6 for c in range(n_ch)):
        flags.append("zero_variance")
    if any(out.get(f"ch{c}_spike_ratio", 0) > 0.2 for c in range(n_ch)):
        flags.append("excess_spikes")
    out["n_flags"] = len(flags)
    out["flags"] = ";".join(flags) if flags else "ok"
    out["max_kurtosis"] = float(max(per_ch_kurt)) if per_ch_kurt else np.nan
    out["max_crest"] = float(max(per_ch_crest)) if per_ch_crest else np.nan
    out["usable"] = int(len(flags) == 0)
    return out


def quality_report(files: Sequence[Path], class_of: Dict[str, str],
                   condition_of: Optional[Dict[str, str]] = None,
                   fs: Optional[float] = None,
                   window_length: int = 2048,
                   out_dir: str | Path = "outputs/quality",
                   make_plots: bool = True,
                   channels: Optional[Sequence[int]] = None) -> pd.DataFrame:
    """对文件列表逐个检测并落盘报告。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in files:
        p = Path(p)
        try:
            sig = load_signal(p)
            rec = check_signal(sig, fs=fs, window_length=window_length,
                               channels=channels)
            rec["error"] = ""
        except Exception as exc:  # 损坏文件不影响整批检测
            logger.warning("读取失败 %s: %s", p.name, exc)
            rec = {"n_channels": np.nan, "n_samples": np.nan, "flags": "read_error",
                   "n_flags": 1, "usable": 0, "error": str(exc)}
        rec["file"] = p.name
        rec["path"] = str(p)
        rec["class"] = class_of.get(str(p), class_of.get(p.name, "unknown"))
        if condition_of:
            rec["condition"] = condition_of.get(str(p), condition_of.get(p.parent.name, ""))
        rows.append(rec)
    df = pd.DataFrame(rows)

    ordered = ["file", "class", "condition", "n_samples", "n_channels", "duration_s",
               "flags", "n_flags", "usable", "max_kurtosis", "max_crest"]
    cols = [c for c in ordered if c in df.columns] + [c for c in df.columns if c not in ordered]
    df = df[cols]

    man_dir = out_dir
    df.to_csv(man_dir / "quality_report.csv", index=False, encoding="utf-8-sig")
    (man_dir / "invalid_samples.csv").write_text(
        df[df["usable"] == 0].to_csv(index=False), encoding="utf-8-sig"
    )
    manifest = df[[c for c in ["file", "class", "condition", "n_samples", "n_channels", "flags"]
                   if c in df.columns]].copy()
    manifest.to_csv(man_dir / "dataset_manifest.csv", index=False, encoding="utf-8-sig")

    summary = (df.groupby("class")["usable"].agg(["count", "sum", "mean"])
               .rename(columns={"count": "files", "sum": "usable", "mean": "usable_ratio"}))
    summary.to_csv(man_dir / "class_summary.csv", encoding="utf-8-sig")

    if make_plots:
        plot_class_distribution(df, man_dir / "class_distribution.png")
        try:
            plot_signal_preview(files, class_of, man_dir / "signal_preview.png")
        except Exception as exc:  # 预览失败不影响主流程
            logger.warning("波形预览失败: %s", exc)
    logger.info("质量检测完成: %d 个文件, %d 个可用", len(df), int(df["usable"].sum()))
    return df


# --------------------------------------------------------------------------- #
# 绘图
# --------------------------------------------------------------------------- #
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_class_distribution(df: pd.DataFrame, path: str | Path) -> None:
    plt = _plt()
    counts = df.groupby(["class", "usable"]).size().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    counts.plot(kind="bar", stacked=True, ax=ax,
                color=["#4C78A8", "#E45756"][: counts.shape[1]])
    ax.set_xlabel("Class")
    ax.set_ylabel("Files")
    ax.set_title("Class distribution / usability")
    ax.legend(["usable", "flagged"][: counts.shape[1]] if counts.shape[1] <= 2 else None)
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_signal_preview(files: Sequence[Path], class_of: Dict[str, str],
                        path: str | Path, n_show: int = 5, length: int = 4096) -> None:
    plt = _plt()
    picks: List[Path] = []
    seen = set()
    for p in files:
        p = Path(p)
        c = class_of.get(str(p), class_of.get(p.name, "?"))
        if c not in seen:
            seen.add(c)
            picks.append(p)
        if len(picks) >= n_show:
            break
    if not picks:
        return
    fig, axes = plt.subplots(len(picks), 1, figsize=(9, 1.6 * len(picks)), dpi=150,
                             sharex=True, squeeze=False)
    for ax, p in zip(axes[:, 0], picks):
        sig = load_signal(p)
        s = sig[0, :length]
        ax.plot(s, lw=0.6, color="#4C78A8")
        ax.set_ylabel(class_of.get(str(p), class_of.get(p.name, "?")), fontsize=8)
        ax.tick_params(labelsize=7)
    axes[-1, 0].set_xlabel("Sample")
    fig.suptitle("Signal preview", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
