"""模型注册表与统一构建入口。"""
from __future__ import annotations

from typing import Any, Dict, Optional, Type

import torch.nn as nn

from windgear.models.cnn1d import CNN1D
from windgear.models.resnet1d import ResNet1D
from windgear.models.caresnet import CAResNet
from windgear.models.caresnet_ud import CAResNetUD
from windgear.models.udnet_caresnet import UDNetCAResNet

_REGISTRY: Dict[str, Type[nn.Module]] = {
    "cnn1d": CNN1D,
    "cnn": CNN1D,
    "resnet1d": ResNet1D,
    "resnet": ResNet1D,
    "caresnet": CAResNet,
    "ca-resnet": CAResNet,
}


def available_models():
    return sorted({
        "cnn1d", "resnet1d", "caresnet",
        "caresnet_ud_m0_gap", "caresnet_ud_m1", "caresnet_ud_m2",
        "caresnet_ud_m3", "caresnet_ud_m4", "caresnet_ud_m5",
        "udnet_caresnet",
    })


def build_model(name: str, in_channels: int = 1, num_classes: int = 5,
                dropout: float = 0.0, width_mult: float = 1.0,
                head: str = "flatten", length: int = 2048,
                ud_config: Optional[Dict[str, Any]] = None) -> nn.Module:
    key = name.lower()
    if key == "udnet_caresnet":
        allowed = {
            "feature_channels", "num_udl_layers", "mask_prob", "fem_heads",
            "train_mc_samples", "eval_mc_samples", "attn_dropout", "likelihood",
        }
        ud_kwargs = {k: v for k, v in dict(ud_config or {}).items() if k in allowed}
        return UDNetCAResNet(
            in_channels=in_channels, num_classes=num_classes, length=length,
            **ud_kwargs,
        )
    if key.startswith("caresnet_ud_") or key == "caresnet_ud":
        variant = key.removeprefix("caresnet_ud_") if key != "caresnet_ud" else "m5"
        allowed = {
            "mask_prob", "fem_heads", "train_mc_samples",
            "train_aleatoric_samples", "eval_mc_samples",
            "eval_aleatoric_samples", "attn_dropout",
        }
        ud_kwargs = {k: v for k, v in dict(ud_config or {}).items() if k in allowed}
        return CAResNetUD(
            in_channels=in_channels, num_classes=num_classes, variant=variant,
            **ud_kwargs,
        )
    if key not in _REGISTRY:
        raise KeyError(f"未知模型 {name}，可选: {available_models()}")
    cls = _REGISTRY[key]
    if cls is CAResNet:
        return cls(in_channels=in_channels, num_classes=num_classes,
                   dropout=dropout, width_mult=width_mult, head=head,
                   length=length)
    return cls(in_channels=in_channels, num_classes=num_classes,
               dropout=dropout, width_mult=width_mult)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


__all__ = ["build_model", "count_parameters", "available_models",
           "CNN1D", "ResNet1D", "CAResNet", "CAResNetUD", "UDNetCAResNet"]
