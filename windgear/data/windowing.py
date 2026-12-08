"""切窗与样本容器。

关键规范：先按"原始记录文件/采集批次"划分 train/calib/test，再在各自内部切窗。
本模块只负责切窗，划分逻辑在 dataset.py 中，避免相邻窗口跨集合造成泄漏。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd


@dataclass
class WindowedSet:
    """一个数据划分的全部窗口。

    x    : [N, C, L] float32
    y    : [N] int64
    meta : 每窗口一行的元数据（group/class/condition/speed/split）
    """

    x: np.ndarray
    y: np.ndarray
    meta: pd.DataFrame = field(default_factory=pd.DataFrame)
    class_names: Optional[list] = None
    split: str = "train"

    def __post_init__(self) -> None:
        self.x = np.ascontiguousarray(self.x, dtype=np.float32)
        self.y = np.asarray(self.y, dtype=np.int64)

    def __len__(self) -> int:
        return int(self.x.shape[0])

    @property
    def num_classes(self) -> int:
        return int(self.y.max()) + 1 if len(self.y) else 0

    def class_counts(self) -> Dict[int, int]:
        vals, counts = np.unique(self.y, return_counts=True)
        return {int(v): int(c) for v, c in zip(vals, counts)}

    def subset(self, idx: np.ndarray | list) -> "WindowedSet":
        idx = np.asarray(idx)
        return WindowedSet(self.x[idx], self.y[idx], self.meta.iloc[idx].reset_index(drop=True),
                           self.class_names, self.split)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = self.meta.copy()
        meta.to_csv(path.with_suffix(".meta.csv"), index=False, encoding="utf-8-sig")
        np.savez_compressed(path.with_suffix(".npz"), x=self.x, y=self.y)

    @classmethod
    def load(cls, path: str | Path, split: str = "train") -> "WindowedSet":
        path = Path(path)
        with np.load(path.with_suffix(".npz")) as npz:
            x, y = npz["x"], npz["y"]
        meta_path = path.with_suffix(".meta.csv")
        meta = pd.read_csv(meta_path) if meta_path.exists() else pd.DataFrame()
        return cls(x, y, meta, split=split)

    def summary(self) -> str:
        return (f"[{self.split}] N={len(self)} C={self.x.shape[1]} L={self.x.shape[2]} "
                f"classes={self.class_counts()}")


def make_windows(x: np.ndarray, length: int, stride: int,
                 max_windows: Optional[int] = None,
                 normalize: str = "per_window_std",
                 global_std: Optional[float] = None) -> np.ndarray:
    """把 [C, T] 连续信号切为 [N, C, L] 窗口。

    - 信号短于 window_length 时用 reflect 填充成一个窗口（推理接口需要）
    - max_windows 采用等间隔抽样，保证覆盖整段记录
    - normalize: per_window_std / global_std / none
    """
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[None, :]
    n_ch, n = x.shape
    if n < length:
        pad = length - n
        x = np.pad(x, ((0, 0), (0, pad)), mode="reflect" if n > 1 else "constant")
        n = length

    n_win = (n - length) // stride + 1
    starts = np.arange(n_win) * stride
    if max_windows and n_win > max_windows:
        starts = np.linspace(0, n_win - 1, max_windows).round().astype(int)
        starts = np.unique(starts * stride)
    idx = starts[:, None] + np.arange(length)[None, :]
    win = x[:, idx].transpose(1, 0, 2)  # [N, C, L]

    if normalize == "per_window_std":
        scale = win.std(axis=2, keepdims=True) + 1e-8
        win = (win - win.mean(axis=2, keepdims=True)) / scale
    elif normalize == "global_std":
        s = global_std if global_std and global_std > 0 else (win.std() + 1e-8)
        win = win / s
    elif normalize not in (None, "none"):
        raise ValueError(f"未知归一化方式: {normalize}")
    return np.ascontiguousarray(win, dtype=np.float32)
