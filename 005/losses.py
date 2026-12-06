"""Feature distribution losses for experiment 005."""
from __future__ import annotations
import torch

def _cov(x):
    x=x.flatten(1); x=x-x.mean(0,keepdim=True); return x.T@x/max(1,x.shape[0]-1)

def classwise_coral_loss(source, target, labels, min_count=2):
    total=source.new_zeros(()); count=0
    for c in labels.unique().tolist():
        a=source[labels==c]; b=target[labels==c]
        if len(a)<min_count or len(b)<min_count: continue
        total=total+(a.flatten(1).mean(0)-b.flatten(1).mean(0)).pow(2).mean()+(_cov(a)-_cov(b)).pow(2).mean(); count+=1
    return total/count if count else total
