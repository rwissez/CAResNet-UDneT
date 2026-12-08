"""WT-Planetary 风格的仿真振动数据生成器。

为什么需要它
------------
真实数据集是 ~19 GB 的 Git-LFS 大文件，短期内无法下载。为了让整条
"切窗 → 训练 → 温度缩放 → 熵 → 阈值决策 → 评价" 链路可以被真实验证，
这里按行星齿轮箱的机理生成同结构的仿真数据。

设计要点（同时决定"任务难度"和"不确定性是否有意义"）：

* 背景 = 啮合谐波（随转速线性移动）+ 传感器噪声；
* 故障 = 共振带上的周期冲击串（冲击重复率 1×/转 或 2×/转）+ 不同的衰减长度；
* 磨损 = 没有冲击，表现为啮合分量的 1× 转频调制与谐波畸变；
* 每个文件的冲击幅值按"背景标准差"标定，严重程度随机；
  轻故障样本与正常样本高度重叠 —— 这些样本既容易判错，也应当是
  模型最不确定的样本，这正是风险—覆盖率分析要展示的东西；
* 转速 20/25 训练、25 测试（同一转速、不同采集段）、35 作为跨工况集。

它不能替代真实实验结论，但足以验证方法与代码的正确性。真实数据接入后，
只需把 data.root 指向真实目录，其余代码完全不变。
"""
from __future__ import annotations

import json
import logging
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from windgear import CLASS_NAMES

logger = logging.getLogger(__name__)


@dataclass
class SimConfig:
    fs: int = 48000
    duration: float = 4.0
    n_channels: int = 1
    z_mesh: int = 27
    speeds: Dict[str, Sequence[int]] = field(default_factory=lambda: {
        "train": (20, 25), "calib": (20, 25), "test": (20, 25), "test_ood": (35,),
    })
    conditions: Sequence[int] = (1, 2)
    n_rec: Dict[str, int] = field(default_factory=lambda: {
        "train": 10, "calib": 4, "test": 3, "test_ood": 5,
    })
    # 故障严重程度：0 → 几乎不可见，1 → 很明显
    severity_range: Tuple[float, float] = (0.15, 1.0)
    # 背景噪声标准差（相对啮合分量）
    noise_range: Tuple[float, float] = (0.15, 0.45)
    difficulty: float = 0.55
    seed: int = 2024


def _stable_seed(key: str, salt: int) -> int:
    return (zlib.crc32(key.encode("utf-8")) ^ (salt * 2654435761)) % (2 ** 32)


def _colored_noise(rng: np.random.Generator, n: int, alpha: float = 0.97) -> np.ndarray:
    """一阶低通白噪声，近似 1/f 背景噪声，比纯白噪声更接近实测。"""
    from scipy.signal import lfilter

    w = rng.standard_normal(n)
    y = lfilter([1.0 - alpha], [1.0, -alpha], w)
    return y / (y.std() + 1e-12)


def _band_noise(rng: np.random.Generator, n: int, fs: int,
                lo: float = 1800.0, hi: float = 5200.0) -> np.ndarray:
    """共振带内的带限噪声：冲击衰减振荡的背景，使冲击更接近真实测点。"""
    from scipy.signal import butter, sosfilt

    sos = butter(4, [lo, min(hi, fs / 2 - 100)], btype="bandpass", fs=fs, output="sos")
    x = sosfilt(sos, rng.standard_normal(n))
    return x / (x.std() + 1e-12)


def _mesh_signal(rng: np.random.Generator, n: int, fs: int, f_r: float,
                 f_m: float, amp: float = 1.0) -> np.ndarray:
    t = np.arange(n) / fs
    x = np.zeros(n)
    for k in range(1, 4):
        a = amp / (k ** 1.3)
        x += a * np.sin(2 * np.pi * k * f_m * t + rng.uniform(0, 2 * np.pi))
    x += 0.10 * amp * np.sin(2 * np.pi * f_r * t + rng.uniform(0, 2 * np.pi))
    return x


def _ringing(n_res: int, fs: int, f_n: float, zeta: float) -> np.ndarray:
    t = np.arange(n_res) / fs
    env = np.exp(-zeta * 2 * np.pi * f_n * t)
    return env * np.sin(2 * np.pi * f_n * t)


def _add_impacts(x: np.ndarray, fs: int, times: np.ndarray, amps: np.ndarray,
                 f_n: float, zeta: float, n_res: int) -> None:
    ring = _ringing(n_res, fs, f_n, zeta)
    n = x.size
    for ti, a in zip(times, amps):
        i0 = int(ti * fs)
        if i0 >= n or i0 < 0:
            continue
        seg = ring[: min(n_res, n - i0)]
        x[i0:i0 + seg.size] += a * seg


def _fault_component(cls: str, rng: np.random.Generator, n: int, fs: int,
                     f_r: float, f_m: float) -> np.ndarray:
    """返回零均值、单位峰值（磨损为近似单位 RMS）的故障成分。"""
    t = np.arange(n) / fs
    out = np.zeros(n)
    rev = 1.0 / f_r
    f_n = rng.uniform(2800, 3400)
    # 共振衰减长度：6~12 ms，占窗口的 15%~30%，CNN 很容易看到
    f_n = float(f_n)

    if cls == "healthy":
        return out

    if cls == "broken":
        # 断齿：每转一次强冲击，衰减 ~8 ms
        times = np.arange(0.5 * rev, n / fs, rev)
        times = times + rng.normal(0, 0.002, size=times.size)
        _add_impacts(out, fs, times, np.ones_like(times), f_n, 0.012, int(0.016 * fs))
        out += 0.15 * np.sin(2 * np.pi * f_m * t)

    elif cls == "missing_tooth":
        # 缺齿：每转一次、衰减更长（~14 ms）、频率更低
        times = np.arange(0.25 * rev, n / fs, rev)
        times = times + rng.normal(0, 0.0025, size=times.size)
        _add_impacts(out, fs, times, 1.15 * np.ones_like(times), f_n * 0.82, 0.008,
                     int(0.022 * fs))

    elif cls == "root_crack":
        # 齿根裂纹：每转两次、一强一弱、衰减 ~5 ms
        for k, a in enumerate((1.0, 0.5)):
            times = np.arange((0.2 + 0.5 * k) * rev, n / fs, rev)
            times = times + rng.normal(0, 0.0015, size=times.size)
            _add_impacts(out, fs, times, a * np.ones_like(times), f_n, 0.018,
                         int(0.010 * fs))
        out += 0.2 * np.sin(2 * np.pi * (f_m - f_r) * t)

    elif cls == "wear":
        # 磨损：无冲击，啮合分量被 1× 转频深度调制 + 谐波畸变
        out += np.sin(2 * np.pi * f_m * t) * (0.55 + 0.45 * np.sin(2 * np.pi * f_r * t))
        out += 0.55 * np.sin(2 * np.pi * 2 * f_m * t)
        out += 0.25 * np.sin(2 * np.pi * 3 * f_m * t)
        out += 0.10 * _colored_noise(rng, n, 0.995)
        out /= out.std() + 1e-12
        return out

    else:
        raise ValueError(f"未知类别: {cls}")

    peak = float(np.max(np.abs(out)))
    return out / peak if peak > 0 else out


def _two_channel(x: np.ndarray, rng: np.random.Generator, fs: int) -> np.ndarray:
    """由单通道生成第二个通道：延迟 + 高频共振路径 + 独立噪声。"""
    from scipy.signal import butter, sosfilt

    delay = int(rng.integers(2, 8))
    y = np.roll(x, delay)
    sos = butter(4, [1800, 6000], btype="bandpass", fs=fs, output="sos")
    y = 0.75 * y + 0.45 * sosfilt(sos, y)
    y = y / (y.std() + 1e-12) * x.std()
    return y


def simulate_recording(cfg: SimConfig, cls: str, speed: int,
                       rng: np.random.Generator) -> np.ndarray:
    """生成一段 [C, N] 记录。"""
    n = int(cfg.fs * cfg.duration)
    f_r = speed * 1.15 * rng.uniform(0.99, 1.01)            # 输入轴转频
    f_m = cfg.z_mesh * f_r                                   # 啮合频率
    load = rng.uniform(0.75, 1.25)
    d = cfg.difficulty

    lo, hi = cfg.severity_range
    severity = lo + (hi - lo) * rng.beta(1.8, 2.2)
    n_lo, n_hi = cfg.noise_range
    noise = float(np.exp(rng.uniform(np.log(n_lo), np.log(n_hi))) * (1 + 0.2 * d))

    # 背景：啮合谐波 + 带限噪声（共振带）+ 低速漂移
    env = 1.0 + 0.2 * np.sin(
        2 * np.pi * rng.uniform(0.2, 1.0) * np.arange(n) / cfg.fs
        + rng.uniform(0, 2 * np.pi)
    )
    bg = _mesh_signal(rng, n, cfg.fs, f_r, f_m, amp=rng.uniform(0.5, 0.7))
    bg = bg + noise * env * (0.75 * _band_noise(rng, n, cfg.fs)
                             + 0.25 * rng.standard_normal(n))
    sigma = float(bg.std()) + 1e-12

    if cls == "healthy":
        x = bg
    else:
        fault = _fault_component(cls, rng, n, cfg.fs, f_r, f_m)
        if cls == "wear":
            target_rms = (0.45 + 1.1 * severity) * sigma
            x = bg + fault * target_rms
        else:
            # 冲击峰值 = (1.2 + 5.5*severity) 倍背景标准差
            target_peak = (1.0 + 5.0 * severity) * sigma
            x = bg + fault * target_peak

    x = (x * load * rng.uniform(0.85, 1.15)).astype(np.float32)
    if cfg.n_channels == 1:
        return x[None, :]
    x2 = _two_channel(x, rng, cfg.fs)
    return np.stack([x, x2], axis=0)


def generate_dataset(out_root: str | Path, cfg: Optional[SimConfig] = None) -> Dict[str, object]:
    """按 presplit 目录结构生成数据。"""
    cfg = cfg or SimConfig()
    out_root = Path(out_root)
    meta_rows = []

    for split in ("train", "calib", "test", "test_ood"):
        for cls in CLASS_NAMES:
            cdir = out_root / split / cls
            cdir.mkdir(parents=True, exist_ok=True)
            for cond in cfg.conditions:
                for speed in cfg.speeds[split]:
                    for i in range(cfg.n_rec[split]):
                        key = f"{split}|{cls}|{cond}|{speed}|{i}"
                        rng = np.random.default_rng(_stable_seed(key, cfg.seed))
                        sig = simulate_recording(cfg, cls, speed, rng)
                        name = f"{cls}_c{cond}_s{speed}_r{i:02d}.npy"
                        np.save(cdir / name, sig)
                        meta_rows.append({
                            "split": split, "class": cls, "condition": cond,
                            "speed": speed, "file": name,
                            "n_channels": int(sig.shape[0]),
                            "n_samples": int(sig.shape[1]),
                        })
            logger.info("生成 %s/%s 完成", split, cls)

    info = {
        "sim_config": {
            "fs": cfg.fs, "duration": cfg.duration, "n_channels": cfg.n_channels,
            "speeds": {k: list(v) for k, v in cfg.speeds.items()},
            "severity_range": list(cfg.severity_range),
            "noise_range": list(cfg.noise_range),
            "difficulty": cfg.difficulty, "seed": cfg.seed,
        },
        "n_recordings": len(meta_rows),
    }
    (out_root / "dataset_info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    import pandas as pd
    pd.DataFrame(meta_rows).to_csv(out_root / "recordings.csv", index=False,
                                   encoding="utf-8-sig")
    logger.info("共生成 %d 段记录 -> %s", len(meta_rows), out_root)
    return info
