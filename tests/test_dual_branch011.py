import sys
from pathlib import Path
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"011"))
from train import OrderBranch, order_spectrum


def test_order_branch_starts_at_baseline_and_can_learn():
    branch=OrderBranch()
    x=torch.randn(4,160)
    base=torch.randn(4,5)
    _,fused=branch(x,base)
    torch.testing.assert_close(fused,base)
    torch.nn.functional.cross_entropy(fused,torch.tensor([0,1,2,3])).backward()
    assert branch.fusion[-1].weight.grad.abs().sum()>0


def test_order_spectrum_has_fixed_finite_shape():
    x=torch.randn(2,1,4096)
    result=order_spectrum(x,torch.tensor([20.,25.]))
    assert result.shape==(2,160)
    assert bool(torch.isfinite(result).all())
