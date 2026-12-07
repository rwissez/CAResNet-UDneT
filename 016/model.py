"""WT three-band physical feature correction within one CAResNet class head."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class PhysicsCorrection(nn.Module):
    def __init__(self, physical_dim: int, feature_channels: int = 192):
        super().__init__()
        self.register_buffer("physical_mean",torch.zeros(physical_dim))
        self.register_buffer("physical_std",torch.ones(physical_dim))
        self.physical=nn.Sequential(nn.Linear(physical_dim,96),nn.LayerNorm(96),nn.GELU(),
                                   nn.Linear(96,64),nn.GELU())
        self.auxiliary=nn.Linear(64,5)
        self.local=nn.Sequential(nn.Conv1d(feature_channels+64,96,1),nn.GELU(),
                                 nn.Conv1d(96,96,3,padding=1),nn.GELU(),
                                 nn.Conv1d(96,feature_channels,1))
        nn.init.zeros_(self.local[-1].weight)
        nn.init.zeros_(self.local[-1].bias)
        self.gate=nn.Sequential(nn.Linear(64+4,32),nn.GELU(),nn.Linear(32,1))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def fit_physics(self, source: torch.Tensor) -> None:
        x=torch.log1p(source.clamp_min(0))
        self.physical_mean.copy_(x.mean(0))
        self.physical_std.copy_(x.std(0,unbiased=False).clamp_min(1e-4))

    def forward(self, feature: torch.Tensor, physical: torch.Tensor,
                head: nn.Module, mode: str = "gated") -> dict:
        z=((torch.log1p(physical.clamp_min(0))-self.physical_mean)/self.physical_std).clamp(-10,10)
        p=self.physical(z)
        aux=self.auxiliary(p)
        base=head(feature.flatten(1))
        a=base.softmax(1)
        b=aux.softmax(1)
        ae=-(a*a.clamp_min(1e-8).log()).sum(1,keepdim=True)
        be=-(b*b.clamp_min(1e-8).log()).sum(1,keepdim=True)
        am=a.topk(2,dim=1).values.diff(dim=1).abs()
        bm=b.topk(2,dim=1).values.diff(dim=1).abs()
        decision=torch.cat([p,ae,be,am,bm],1)
        gate=self.gate(decision).sigmoid() if mode=="gated" else torch.ones_like(ae)
        joined=torch.cat([feature,p[:,:,None].expand(-1,-1,feature.shape[-1])],1)
        delta=self.local(joined)
        scale=feature.square().mean((1,2),keepdim=True).sqrt().clamp_min(1e-5)
        delta=0.5*scale*torch.tanh(delta/scale)
        corrected=feature+gate[:,:,None]*delta
        logits=head(corrected.flatten(1))
        return {"logits":logits,"base_logits":base,"physical_logits":aux,
                "gate":gate.squeeze(1),"delta_ratio":(delta.square().mean((1,2))+1e-12).sqrt()/scale.flatten()}
