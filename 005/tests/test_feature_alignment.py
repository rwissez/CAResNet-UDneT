import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from model import AlignedFeatureCAResNet
from losses import classwise_coral_loss


def test_aligned_model_keeps_identity_logits_at_initialization():
    torch.manual_seed(0)
    m = AlignedFeatureCAResNet(length=128, num_classes=5, mc_samples=2).eval()
    x = torch.randn(2, 1, 128)
    with torch.no_grad():
        got = m(x)
        expected = m.classifier(x)
    torch.testing.assert_close(got, expected, atol=1e-6, rtol=1e-6)


def test_classwise_coral_is_zero_for_identical_class_features():
    x = torch.randn(4, 3, 8)
    assert classwise_coral_loss(x, x.clone(), torch.tensor([0, 0, 1, 1])) == 0
