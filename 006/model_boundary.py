"""Boundary-aware feature model built on experiment 005."""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '005'))
from model import AlignedFeatureCAResNet

class BoundaryFeatureCAResNet(AlignedFeatureCAResNet):
    def __init__(self, *args, embedding_dim=64, **kwargs):
        super().__init__(*args, **kwargs)
        from torch import nn
        c=self.classifier.feature_channels
        self.embedding=nn.Sequential(nn.AdaptiveAvgPool1d(1),nn.Flatten(),nn.Linear(c,embedding_dim))
    def forward_with_details(self,x):
        out=super().forward_with_details(x); out['embedding']=self.embedding(out['corrected_feature']); return out
