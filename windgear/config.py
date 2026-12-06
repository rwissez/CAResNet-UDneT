"""配置加载、随机种子与设备选择。

配置使用 JSON（避免额外依赖），支持三级覆盖：
默认配置 < 配置文件 < 命令行 --set 覆盖。
"""
from __future__ import annotations

import copy
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import numpy as np
import torch

from windgear import CLASS_NAMES

# --------------------------------------------------------------------------- #
# 默认配置
# --------------------------------------------------------------------------- #
DEFAULT_CONFIG: Dict[str, Any] = {
    "project": {"name": "WindGear-Uncertainty", "version": "0.1.0"},
    "data": {
        "root": "data/wt_planetary",
        # presplit: root/{train,calib,test}/<class>/* ; flat: root/<class>/**/*
        "layout": "presplit",
        "class_names": list(CLASS_NAMES),
        "channels": [0],           # 使用第几个通道（0 起始），可多选
        "sample_rate": 48000,
        "window_length": 2048,
        "window_stride": 1024,
        "max_windows_per_file": 400,
        "max_windows_per_class": None,
        "normalize": "per_window_std",   # per_window_std | global_std | none
        "split": {
            "ratios": {"train": 0.6, "calib": 0.2, "test": 0.2},
            "seed": 42,
            # flat 模式下按目录名强制的划分，例如 {"1": "train", "2": "test"}
            "condition_map": {},
        },
        "num_workers": 0,
        "cache_dir": "data/cache",
    },
    "model": {
        "name": "caresnet",
        "num_classes": 5,
        "in_channels": 1,
        "width_mult": 1.0,
        "dropout": 0.0,
        "head": "flatten",         # flatten（官方 CAResNet）| gap
        "eca": "relu",             # 官方实现使用 relu 而非 sigmoid，保持一致
        "ud": {
            "mask_prob": 0.15,
            "fem_heads": 4,
            "train_mc_samples": 2,
            "train_aleatoric_samples": 4,
            "val_mc_samples": 4,
            "val_aleatoric_samples": 4,
            "eval_mc_samples": 20,
            "eval_aleatoric_samples": 8,
            "attn_dropout": 0.0,
            "lambda_aleatoric": 0.25,
            "lambda_feature": 0.0,
        },
    },
    "train": {
        "epochs": 30,
        "batch_size": 64,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "optimizer": "adamw",
        "scheduler": "cosine",
        "warmup_epochs": 1,
        "label_smoothing": 0.0,
        "amp": True,
        "grad_clip": 5.0,
        "early_stop_patience": 8,
        "val_metric": "macro_f1",
        "class_weight": "none",    # none | balanced
        "seed": 0,
        # 不同模型对学习率敏感度不同，官方 CAResNet 使用 2e-4
        "lr_overrides": {"caresnet": 0.0002, "resnet1d": 0.0005},
    },
    "calibration": {
        # temperature | temperature_ece | bcts | bcts_ece | none
        "method": "temperature",
        "max_iter": 200,
        "lr": 0.01,
        "min_t": 0.05,
        "max_t": 20.0,
    },
    "uncertainty": {
        "primary": "entropy",      # entropy | msp | margin | energy
        "threshold": {
            "mode": "coverage",    # coverage | risk | fixed
            "target_coverage": 0.80,
            "target_risk": 0.05,
            "min_coverage": 0.50,
            "confidence_z": 1.64,  # 风险模式下风险上界的置信系数（单侧 95%）
            "fixed": 0.5,
        },
        "ece_bins": 15,
        "adaptive_bins": 10,
    },
    "eval": {"batch_size": 256, "num_workers": 0},
    "output": {"root": "outputs"},
}


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #
def deep_update(base: Dict[str, Any], patch: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: Optional[str | Path] = None,
                overrides: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    """加载 JSON 配置并应用 `key.sub=value` 形式的覆盖。"""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if path:
        with open(path, "r", encoding="utf-8-sig") as f:
            cfg = deep_update(cfg, json.load(f))
    if overrides:
        for item in overrides:
            if "=" not in item:
                raise ValueError(f"覆盖项格式应为 key=value: {item}")
            key, raw = item.split("=", 1)
            patch: Dict[str, Any] = {}
            node = patch
            parts = key.split(".")
            for p in parts[:-1]:
                node[p] = {}
                node = node[p]
            node[parts[-1]] = _parse_scalar(raw)
            cfg = deep_update(cfg, patch)
    return cfg


def _parse_scalar(raw: str) -> Any:
    low = raw.strip().lower()
    if low in {"true", "false"}:
        return low == "true"
    if low in {"none", "null"}:
        return None
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        pass
    return raw


def save_config(cfg: Dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)


def set_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


def resolve_device(pref: str = "auto") -> torch.device:
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(pref)


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def resolve_path(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else project_root() / p
