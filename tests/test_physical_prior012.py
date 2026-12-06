import sys
from pathlib import Path

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"012"))
from loss import missing_tooth_prior_loss


def test_soft_prior_prefers_missing_class_only_for_high_order_response():
    logits=torch.zeros(2,5,requires_grad=True)
    response=torch.tensor([4.,1.])
    loss=missing_tooth_prior_loss(logits,response,2.8)
    loss.backward()
    assert logits.grad[0,2]<0
    assert logits.grad[1,2]>0
