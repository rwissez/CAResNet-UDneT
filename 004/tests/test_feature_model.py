import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import FeatureCorrectionCAResNet


def test_identity_start_matches_caresnet_and_preserves_input():
    torch.manual_seed(1)
    model = FeatureCorrectionCAResNet(length=128, num_classes=5).eval()
    x = torch.randn(2, 1, 128)
    before = x.clone()
    with torch.no_grad():
        details = model.forward_with_details(x)
        baseline = model.classifier(x)
    torch.testing.assert_close(details['logits'], baseline, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(x, before)
    assert details['feature_gate'].shape == (2, model.classifier.feature_channels, 2)


def test_feature_correction_receives_classification_gradient():
    model = FeatureCorrectionCAResNet(length=128, num_classes=5)
    out = model(torch.randn(2, 1, 128))
    torch.nn.functional.cross_entropy(out, torch.tensor([0, 1])).backward()
    assert model.correction[-1].weight.grad.abs().sum() > 0
