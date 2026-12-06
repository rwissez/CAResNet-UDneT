import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from model_boundary import BoundaryFeatureCAResNet


def test_boundary_model_exposes_embeddings_and_gate():
    m = BoundaryFeatureCAResNet(length=128, num_classes=5, mc_samples=2)
    out = m.forward_with_details(torch.randn(3, 1, 128))
    assert out['embedding'].shape[0] == 3
    assert out['feature_gate'].shape[0] == 3
