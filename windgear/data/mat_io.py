"""振动信号文件读取。

支持的格式：.mat (v5/v7, 以及 v7.3 需 h5py)、.npy、.npz、.csv/.txt。
统一输出 ``ndarray[C, T]`` 的 float32，C 为通道数。

WT-Planetary 的 .MAT 文件内部变量名未在 README 中给出，因此这里采用
"自动挑选最大数值数组" 的策略，并把候选变量打印/记录到质量报告中，
方便第一次接入真实数据时人工确认。
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

_SIGNAL_SUFFIXES = {".mat", ".npy", ".npz", ".csv", ".txt"}


def _as_channels(arr: np.ndarray) -> np.ndarray:
    """把任意数值数组整理成 [C, T]。"""
    arr = np.asarray(arr)
    if arr.dtype.kind in "OUSV":
        raise TypeError(f"非数值数组: dtype={arr.dtype}")
    arr = np.squeeze(arr)
    if arr.ndim == 0:
        raise ValueError("标量不是有效信号")
    if arr.ndim == 1:
        arr = arr[None, :]
    elif arr.ndim == 2:
        # 约定：较短的一维是通道维（<= 8），否则按行优先
        if arr.shape[0] <= 8 and arr.shape[0] < arr.shape[1]:
            pass
        elif arr.shape[1] <= 8 and arr.shape[1] < arr.shape[0]:
            arr = arr.T
        elif arr.shape[0] > arr.shape[1]:
            arr = arr.T
    else:
        arr = arr.reshape(arr.shape[0], -1)
    if not np.issubdtype(arr.dtype, np.floating):
        arr = arr.astype(np.float64)
    return arr.astype(np.float32, copy=False)


def _iter_mat_arrays(node, prefix: str = "") -> List[Tuple[str, np.ndarray]]:
    """递归收集 .mat 中的数值数组（兼容 struct / cell）。"""
    from scipy.io.matlab import mat_struct

    out: List[Tuple[str, np.ndarray]] = []
    if isinstance(node, mat_struct):
        for name in node._fieldnames:
            out.extend(_iter_mat_arrays(getattr(node, name), f"{prefix}{name}."))
    elif isinstance(node, np.ndarray) and node.dtype == object:
        for i, item in enumerate(node.ravel()):
            out.extend(_iter_mat_arrays(item, f"{prefix}[{i}]."))
    elif isinstance(node, np.ndarray) and node.dtype.kind in "biuf":
        out.append((prefix.rstrip("."), node))
    return out


def load_signal(path: str | Path, channel: Optional[List[int]] = None) -> np.ndarray:
    """读取单个记录文件，返回 [C, T] float32。"""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in _SIGNAL_SUFFIXES:
        raise ValueError(f"不支持的文件类型: {path.suffix} ({path.name})")

    if suffix == ".npy":
        arr = np.load(path, allow_pickle=False)
    elif suffix == ".npz":
        with np.load(path, allow_pickle=False) as npz:
            key = "signal" if "signal" in npz else list(npz.keys())[0]
            arr = npz[key]
    elif suffix in {".csv", ".txt"}:
        arr = np.loadtxt(path, delimiter="," if suffix == ".csv" else None)
    else:  # .mat
        arr = _load_mat(path)

    arr = _as_channels(arr)
    if channel:
        missing = [c for c in channel if c >= arr.shape[0]]
        if missing:
            raise IndexError(
                f"{path.name} 只有 {arr.shape[0]} 个通道，请求了 {channel}"
            )
        arr = arr[channel]
    return arr


def _load_mat(path: Path) -> np.ndarray:
    try:
        from scipy.io import loadmat

        mat = loadmat(str(path), squeeze_me=True, struct_as_record=False)
        candidates = []
        for k, v in mat.items():
            if k.startswith("__"):
                continue
            candidates.extend(_iter_mat_arrays(v, f"{k}."))
        if not candidates:
            raise ValueError("未在 .mat 中找到数值数组")
        # 取元素最多的数组作为信号
        name, arr = max(candidates, key=lambda kv: kv[1].size)
        logger.debug("%s -> variable '%s' shape=%s", path.name, name, arr.shape)
        return arr
    except NotImplementedError:
        pass
    except Exception as exc:  # v7.3 或损坏文件
        logger.debug("scipy 读取 %s 失败: %s，尝试 HDF5", path.name, exc)

    try:
        import h5py  # type: ignore
    except ImportError as exc:  # pragma: no cover - 依赖可选
        raise RuntimeError(
            f"{path.name} 可能是 MATLAB v7.3 (HDF5) 格式，需要安装 h5py"
        ) from exc

    best = None
    with h5py.File(path, "r") as f:
        def visit(name, obj):
            nonlocal best
            if isinstance(obj, h5py.Dataset) and obj.dtype.kind in "fiu":
                if best is None or obj.size > best.size:
                    best = obj
        f.visititems(visit)
        if best is None:
            raise ValueError(f"未在 HDF5 中找到数值数组: {path.name}")
        arr = np.asarray(best, dtype=np.float64)
    return arr


def list_recordings(root: str | Path) -> List[Path]:
    """递归列出所有可读记录文件。"""
    root = Path(root)
    # ``rglob`` also yields directories; a directory named ``foo.MAT`` is not a
    # recording and must not enter the quality report.
    files = [p for p in root.rglob("*")
             if p.is_file() and p.suffix.lower() in _SIGNAL_SUFFIXES]
    return sorted(files)


def describe_channels(path: str | Path) -> Dict[str, object]:
    """返回文件的基本结构信息，用于首次接入真实数据时的人工确认。"""
    arr = load_signal(path)
    return {
        "path": str(path),
        "n_channels": int(arr.shape[0]),
        "n_samples": int(arr.shape[1]),
        "dtype": "float32",
        "shape": list(arr.shape),
    }
