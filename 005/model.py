"""Feature-only domain adapter with uncertainty gated residual correction."""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch import nn
from torch.nn import functional as F
from windgear.models.caresnet import CAResNet


class AlignedFeatureCAResNet(nn.Module):
    def __init__(self, length=2048, num_classes=5, dropout=.15, mc_samples=4):
        super().__init__(); self.classifier=CAResNet(length=length,num_classes=num_classes,head='flatten')
        c=self.classifier.feature_channels; self.mc_samples=mc_samples; self.dropout=dropout
        self.correction=nn.Sequential(nn.Conv1d(c,c,3,padding=1,groups=c),nn.GELU(),nn.Conv1d(c,c,1))
        self.gate=nn.Conv1d(2*c,c,1)
        nn.init.zeros_(self.correction[-1].weight); nn.init.zeros_(self.correction[-1].bias)
        nn.init.zeros_(self.gate.weight); nn.init.zeros_(self.gate.bias)
    def forward_with_details(self,x):
        raw=self.classifier.forward_feature_map(x)
        samples=torch.stack([self.correction(F.dropout1d(raw,p=self.dropout,training=True)) for _ in range(self.mc_samples)])
        delta=samples.mean(0); var=samples.var(0,unbiased=False) if self.mc_samples>1 else torch.zeros_like(delta)
        gate=torch.sigmoid(self.gate(torch.cat((raw,torch.log1p(var)),1))); fused=raw+gate*delta
        return {'logits':self.classifier.fc(fused.flatten(1)),'raw_feature':raw,'corrected_feature':fused,
                'correction':delta,'feature_gate':gate,'feature_disagreement':var}
    def forward(self,x): return self.forward_with_details(x)['logits']
