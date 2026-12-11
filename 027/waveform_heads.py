"""Specialized Group-2 waveform heads for the frozen CAResNet backbone."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class AttnPoolHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = nn.Sequential(nn.Conv1d(192, 32, 1), nn.Tanh(), nn.Conv1d(32, 1, 1))
        self.classifier = nn.Sequential(nn.LayerNorm(192), nn.Dropout(.3), nn.Linear(192, 2))

    def weights(self, features):
        return self.attention(features).softmax(-1)

    def forward(self, features):
        return self.classifier((features * self.weights(features)).sum(-1))


class GAPGMPHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = nn.Sequential(nn.LayerNorm(384), nn.Dropout(.3), nn.Linear(384, 2))

    def forward(self, features):
        return self.classifier(torch.cat([features.mean(-1), features.amax(-1)], 1))


class RegFlattenHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = nn.Sequential(nn.LayerNorm(12288), nn.Dropout(.5), nn.Linear(12288, 2))

    def forward(self, features):
        return self.classifier(features.flatten(1))


class GAPHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = nn.Sequential(nn.LayerNorm(192), nn.Dropout(.3), nn.Linear(192, 2))

    def forward(self, features):
        return self.classifier(features.mean(-1))


HEADS = {"attn": AttnPoolHead, "gap_gmp": GAPGMPHead, "flatten": RegFlattenHead, "gap": GAPHead}


class MultiTaskCAResNet(nn.Module):
    def __init__(self, backbone, head_name="attn"):
        super().__init__()
        self.backbone = backbone
        self.head2 = HEADS[head_name]()

    def forward(self, signal):
        features = self.backbone.forward_feature_map(signal)
        return self.backbone.fc(features.flatten(1)), self.head2(features)


def configure_trainable(model: MultiTaskCAResNet, strategy: str):
    if strategy not in {"A", "B_last", "B_full", "C"}:
        raise ValueError(strategy)
    for p in model.backbone.parameters():
        p.requires_grad_(False)
    for p in model.head2.parameters():
        p.requires_grad_(True)
    if strategy == "B_last":
        for p in model.backbone.stage3[-1].parameters():
            p.requires_grad_(True)
    elif strategy in {"B_full", "C"}:
        for p in model.backbone.stage3.parameters():
            p.requires_grad_(True)
    if strategy == "C":
        for p in model.backbone.fc.parameters():
            p.requires_grad_(True)


def group2_loss(logits2, labels):
    mask = (labels == 0) | (labels == 3)
    if not mask.any():
        return logits2.sum() * 0
    return F.cross_entropy(logits2[mask], (labels[mask] == 3).long())


def multitask_loss(logits5, logits2, labels, weight=1.0):
    return F.cross_entropy(logits5, labels) + weight * group2_loss(logits2, labels)
