"""Class boundary objectives for experiment 006."""
from __future__ import annotations
import torch
import torch.nn.functional as F

def supervised_contrastive_loss(z, labels, temperature=.1):
    z=F.normalize(z,dim=1); logits=z@z.T/temperature; n=len(z)
    mask=labels[:,None].eq(labels[None,:]) & ~torch.eye(n,dtype=torch.bool,device=z.device)
    logits=logits-logits.max(1,keepdim=True).values.detach(); exp=torch.exp(logits)*(~torch.eye(n,dtype=torch.bool,device=z.device));
    logp=logits-torch.log(exp.sum(1,keepdim=True).clamp_min(1e-8)); counts=mask.sum(1)
    return (-(logp*mask).sum(1)/counts.clamp_min(1)).masked_select(counts>0).mean()
