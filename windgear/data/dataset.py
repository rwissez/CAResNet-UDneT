"""从目录构建训练/校准/测试窗口集合。

两种目录布局
------------
presplit : root/train/<class>/*.npy  root/calib/...  root/test/...  （可选 test_ood/）
flat     : root/<class>/**/*.MAT         （真实 WT-Planetary 的目录结构）

flat 模式下按"文件级"随机划分 train/calib/test（比例可配），保证同一段连续
采集的所有窗口只会落在一个集合里，避免相邻窗口泄漏。
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from windgear.data.mat_io import load_signal
from windgear.data.corruption import CorruptionConfig, inject_external_noise
from windgear.data.quality import quality_report
from windgear.data.windowing import WindowedSet, make_windows

logger = logging.getLogger(__name__)

SPLIT_NAMES = ("train", "calib", "test", "test_ood", "val")
SIGNAL_SUFFIXES = {".mat", ".npy", ".npz", ".csv", ".txt"}


@dataclass
class Recording:
    path: Path
    cls: str
    split: Optional[str]
    condition: str = ""
    speed: Optional[float] = None
    group: str = ""

    def __post_init__(self) -> None:
        if not self.group:
            self.group = str(self.path)


_SPEED_RE = re.compile(r"(?:^|[_-])(?:speed|spd|s)(\d{1,4})(?=$|[_-])", re.I)
_COND_RE = re.compile(r"(?:^|[_-])(?:cond|c)(\d{1,2})(?=$|[_-])", re.I)


def _parse_meta(path: Path) -> Tuple[str, Optional[float]]:
    stem = path.stem
    cond = ""
    speed: Optional[float] = None
    m = _COND_RE.search(stem)
    if m:
        cond = m.group(1)
    elif path.parent.name.isdigit():
        cond = path.parent.name
    else:
        # WT-Planetary recordings encode condition in the prefix: N1_35.MAT.
        # In a presplit tree the parent directory is the class, not the
        # condition, so this fallback is required to keep the metadata honest.
        m_prefix = re.match(r"[A-Za-z](\d)_", stem)
        if m_prefix:
            cond = m_prefix.group(1)
    m = _SPEED_RE.search(stem)
    if m:
        speed = float(m.group(1))
    else:
        nums = re.findall(r"\d+(?:\.\d+)?", stem)
        if nums:
            try:
                val = float(nums[-1])
                if 0 < val <= 5000:
                    speed = val
            except ValueError:
                pass
    return cond, speed


def scan_recordings(root: str | Path, layout: str,
                    class_names: Sequence[str]) -> List[Recording]:
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(
            f"数据目录不存在: {root}\n"
            f"真实数据请先运行 scripts/download_wt.py，"
            f"或先用 scripts/make_synthetic.py 生成仿真数据。"
        )
    recs: List[Recording] = []
    if layout == "presplit":
        for split in SPLIT_NAMES:
            sdir = root / split
            if not sdir.is_dir():
                continue
            for cls in class_names:
                cdir = sdir / cls
                if not cdir.is_dir():
                    logger.warning("划分 %s 中缺少类别目录 %s", split, cls)
                    continue
                for p in sorted(x for x in cdir.rglob("*") if x.is_file()):
                    if p.suffix.lower() not in SIGNAL_SUFFIXES:
                        continue
                    cond, speed = _parse_meta(p)
                    recs.append(Recording(p, cls, split, cond, speed))
        found = {r.split for r in recs}
        if "train" not in found or "test" not in found:
            raise RuntimeError(f"{root} 中缺少 train/test 划分，实际找到 {sorted(found)}")
    elif layout == "flat":
        for cls in class_names:
            cdir = root / cls
            if not cdir.is_dir():
                logger.warning("缺少类别目录: %s", cdir)
                continue
            for p in sorted(x for x in cdir.rglob("*") if x.is_file()):
                if p.suffix.lower() not in SIGNAL_SUFFIXES:
                    continue
                cond, speed = _parse_meta(p)
                recs.append(Recording(p, cls, None, cond, speed))
    else:
        raise ValueError(f"未知 layout: {layout}")
    return recs


def assign_splits(recs: List[Recording], ratios: Dict[str, float],
                  seed: int = 42,
                  condition_map: Optional[Dict[str, str]] = None) -> None:
    """flat 模式：按类别、文件级别分配划分。"""
    rng = np.random.default_rng(seed)
    by_cls: Dict[str, List[Recording]] = {}
    for r in recs:
        by_cls.setdefault(r.cls, []).append(r)

    for cls, items in by_cls.items():
        if condition_map:
            for r in items:
                if r.condition in condition_map:
                    r.split = condition_map[r.condition]
        rest = [r for r in items if r.split is None]
        rng.shuffle(rest)
        n = len(rest)
        n_test = max(1, int(round(n * ratios.get("test", 0.2)))) if n >= 3 else 0
        n_calib = max(1, int(round(n * ratios.get("calib", 0.2)))) if n >= 3 else 0
        if n - n_test - n_calib < 1:
            n_test = max(0, n - 2)
            n_calib = 1 if n >= 2 else 0
        for i, r in enumerate(rest):
            if i < n_calib:
                r.split = "calib"
            elif i < n_calib + n_test:
                r.split = "test"
            else:
                r.split = "train"
        logger.info("类别 %-14s 文件划分: %s", cls,
                    {s: sum(1 for r in items if r.split == s)
                     for s in ("train", "calib", "test")})


def _cache_key(cfg: dict, recs: List[Recording], split: str) -> str:
    payload = {
        "files": sorted(str(r.path) + f"|{r.path.stat().st_mtime_ns}"
                        for r in recs if r.split == split),
        "window_length": cfg["data"]["window_length"],
        "window_stride": cfg["data"]["window_stride"],
        "channels": cfg["data"]["channels"],
        "normalize": cfg["data"]["normalize"],
        "cap_file": cfg["data"]["max_windows_per_file"],
        "cap_class": cfg["data"]["max_windows_per_class"],
    }
    return hashlib.md5(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


def _build_split(recs: List[Recording], split: str, cfg: dict,
                 class_names: Sequence[str], normalize: str,
                 global_std: Optional[np.ndarray] = None) -> WindowedSet:
    d = cfg["data"]
    L, S = int(d["window_length"]), int(d["window_stride"])
    channels = [int(c) for c in d["channels"]]
    xs, ys, metas = [], [], []
    cls_to_idx = {c: i for i, c in enumerate(class_names)}

    for r in recs:
        if r.split != split:
            continue
        try:
            sig = load_signal(r.path, channel=channels)
        except Exception as exc:
            logger.warning("跳过无法读取的文件 %s: %s", r.path.name, exc)
            continue
        win = make_windows(sig, L, S, d["max_windows_per_file"], normalize="none")
        xs.append(win)
        n = win.shape[0]
        ys.append(np.full(n, cls_to_idx[r.cls], dtype=np.int64))
        metas.append(pd.DataFrame({
            "group": str(r.path),
            "file": r.path.name,
            "class": r.cls,
            "split": split,
            "condition": r.condition,
            "speed": r.speed,
        }, index=np.arange(n)))

    if not xs:
        raise RuntimeError(f"划分 {split} 没有可用窗口")
    x = np.concatenate(xs, axis=0)
    y = np.concatenate(ys, axis=0)
    meta = pd.concat(metas, ignore_index=True)

    if normalize == "global_std":
        assert global_std is not None
        x = (x - x.mean(axis=(0, 2), keepdims=True)) / (global_std + 1e-8)
    elif normalize == "per_window_std":
        x = (x - x.mean(axis=2, keepdims=True)) / (x.std(axis=2, keepdims=True) + 1e-8)

    cap = d.get("max_windows_per_class")
    if cap:
        keep = []
        rng = np.random.default_rng(0)
        for c in np.unique(y):
            idx = np.where(y == c)[0]
            if len(idx) > cap:
                idx = rng.choice(idx, cap, replace=False)
            keep.append(idx)
        keep = np.sort(np.concatenate(keep))
        x, y, meta = x[keep], y[keep], meta.iloc[keep].reset_index(drop=True)

    ds = WindowedSet(x, y, meta, list(class_names), split)
    logger.info(ds.summary())
    return ds


def build_datasets(cfg: dict, use_cache: bool = True,
                   run_quality: bool = True) -> Dict[str, WindowedSet]:
    """构建 train / calib / test（以及可选的 test_ood）窗口集合。"""
    d = cfg["data"]
    root = Path(d["root"])
    if not root.is_absolute():
        root = Path(__file__).resolve().parents[2] / root
    class_names = list(d["class_names"])

    recs = scan_recordings(root, d["layout"], class_names)
    if d["layout"] == "flat":
        assign_splits(recs, d["split"]["ratios"], d["split"]["seed"],
                      d["split"]["condition_map"] or None)
    for r in recs:
        if r.split is None:
            raise RuntimeError(f"文件未分配划分: {r.path}")

    if run_quality:
        quality_report(
            [r.path for r in recs],
            class_of={str(r.path): r.cls for r in recs},
            fs=d["sample_rate"],
            window_length=int(d["window_length"]),
            out_dir=Path(cfg["output"]["root"]) / "quality" / root.name,
            channels=d.get("channels"),
        )

    cache_dir = Path(d["cache_dir"])
    if not cache_dir.is_absolute():
        cache_dir = Path(__file__).resolve().parents[2] / cache_dir
    tag = root.name
    normalize = d["normalize"]

    global_std = None
    if normalize == "global_std":
        vals = []
        for r in recs:
            if r.split != "train":
                continue
            try:
                vals.append(load_signal(r.path, channel=[int(c) for c in d["channels"]]))
            except Exception:
                continue
        if vals:
            allv = np.concatenate(vals, axis=1)
            global_std = allv.std(axis=1, keepdims=True).astype(np.float32)

    out: Dict[str, WindowedSet] = {}
    splits = [s for s in SPLIT_NAMES if any(r.split == s for r in recs)]
    for split in splits:
        key = _cache_key(cfg, recs, split)
        prefix = cache_dir / f"{tag}_{split}_{key}"
        if use_cache and prefix.with_suffix(".npz").exists():
            out[split] = WindowedSet.load(prefix, split)
            logger.info("缓存命中 %s", prefix.name)
            continue
        out[split] = _build_split(recs, split, cfg, class_names, normalize, global_std)
        try:
            out[split].save(prefix)
        except Exception as exc:
            logger.warning("缓存写入失败: %s", exc)
    return out


# --------------------------------------------------------------------------- #
# PyTorch
# --------------------------------------------------------------------------- #
DEFAULT_AUGMENT = {"time_shift": 64, "noise": 0.02, "time_warp": 0.06}


class WindowTensorDataset(Dataset):
    """轻量增强：随机时间平移 + 时间伸缩 + 高斯噪声。

    振动信号中故障冲击的相位本来就不固定，随机平移不改变类别语义；
    时间伸缩模拟转速的小幅波动，能明显改善跨工况泛化。
    """

    def __init__(self, ds: WindowedSet, augment=None, seed: int = 0) -> None:
        self.x = torch.from_numpy(ds.x)
        self.y = torch.from_numpy(ds.y)
        if augment is True:
            augment = DEFAULT_AUGMENT
        elif augment in (False, None):
            augment = {}
        self.aug = dict(DEFAULT_AUGMENT, **augment) if augment else {}
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, i: int):
        x = self.x[i].clone()
        if self.aug:
            L = x.shape[-1]
            shift = int(self.rng.integers(-self.aug["time_shift"],
                                          self.aug["time_shift"] + 1))
            if shift:
                x = torch.roll(x, shifts=shift, dims=-1)
            warp = float(self.aug.get("time_warp", 0.0))
            if warp > 0:
                scale = 1.0 + float(self.rng.uniform(-warp, warp))
                new_len = max(8, int(round(L * scale)))
                y = F.interpolate(x.unsqueeze(0), size=new_len,
                                  mode="linear", align_corners=False).squeeze(0)
                if new_len >= L:
                    start = (new_len - L) // 2
                    y = y[:, start:start + L]
                else:
                    pad = L - new_len
                    y = F.pad(y, (pad // 2, pad - pad // 2), mode="replicate")
                x = y
            noise = float(self.aug.get("noise", 0.0))
            if noise > 0:
                x = x + torch.randn_like(x) * noise
        return x, self.y[i]


class PairedWindowTensorDataset(Dataset):
    """Return `(corrupted_input, measured_target, class_id)` for UDNet training."""

    def __init__(self, ds: WindowedSet, corruption: CorruptionConfig | dict | None = None,
                 seed: int = 0) -> None:
        self.x = torch.from_numpy(ds.x)
        self.y = torch.from_numpy(ds.y)
        self.corruption = (corruption if isinstance(corruption, CorruptionConfig)
                           else CorruptionConfig.from_dict(corruption))
        self.seed = int(seed)
        self.generator = torch.Generator().manual_seed(self.seed)

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, i: int):
        clean = self.x[i].clone()
        noisy = inject_external_noise(clean, self.corruption, self.generator)
        return noisy, clean, self.y[i]


def make_loader(ds: WindowedSet, batch_size: int, shuffle: bool,
                num_workers: int = 0, augment=None,
                seed: int = 0, drop_last: bool = False) -> DataLoader:
    torch_ds = WindowTensorDataset(ds, augment=augment, seed=seed)
    return DataLoader(
        torch_ds, batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, drop_last=drop_last,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )


def make_paired_loader(ds: WindowedSet, batch_size: int, shuffle: bool,
                       corruption: CorruptionConfig | dict | None = None,
                       num_workers: int = 0, seed: int = 0,
                       drop_last: bool = False) -> DataLoader:
    torch_ds = PairedWindowTensorDataset(ds, corruption=corruption, seed=seed)
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        torch_ds, batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, drop_last=drop_last,
        pin_memory=torch.cuda.is_available(), persistent_workers=num_workers > 0,
        generator=generator,
    )
