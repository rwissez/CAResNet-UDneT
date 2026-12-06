"""Shape, numerical and gradient tests for the revised M1--M5 model."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from windgear.models.caresnet_ud import CAResNetUD  # noqa: E402
from windgear.models.losses import caresnet_ud_loss  # noqa: E402
from windgear.uncertainty.decision import select_threshold  # noqa: E402


@pytest.mark.parametrize("variant", ["m1", "m2", "m3", "m4", "m5"])
def test_ud_variants_have_five_class_contract(variant):
    torch.manual_seed(0)
    model = CAResNetUD(
        num_classes=5, variant=variant, train_mc_samples=2,
        train_aleatoric_samples=3, eval_mc_samples=2,
        eval_aleatoric_samples=3,
    ).train()
    out = model.forward_with_uncertainty(
        torch.randn(2, 1, 512), mc_samples=2, aleatoric_samples=3
    )
    assert out["logits_final"].shape == (2, 5)
    assert out["logits_mean"].shape == (2, 5)
    assert out["logvar"].shape == (2, 5)
    assert out["feature"].shape == out["enhanced_feature"].shape
    assert out["gate_weight"].shape == (2,)
    assert torch.isfinite(out["logits_final"]).all()
    assert torch.all(out["epistemic_uncertainty"] >= 0)


def test_m5_gate_and_fem_receive_gradients():
    torch.manual_seed(1)
    model = CAResNetUD(
        variant="m5", train_mc_samples=2, train_aleatoric_samples=2,
        eval_mc_samples=2, eval_aleatoric_samples=2,
    ).train()
    y = torch.tensor([0, 4])
    out = model.forward_with_uncertainty(torch.randn(2, 1, 512))
    loss, parts = caresnet_ud_loss(
        out, y, use_aleatoric=True, use_fem=True,
        lambda_aleatoric=0.25, lambda_feature=1e-4,
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert parts["aleatoric_nll"] > 0
    grads = [p.grad for p in model.fem.parameters() if p.requires_grad]
    assert any(g is not None and torch.isfinite(g).all() and g.abs().sum() > 0 for g in grads)


def test_m4_fixed_gate_and_m5_bounded_gate():
    x = torch.randn(2, 1, 512)
    m4 = CAResNetUD(variant="m4", eval_mc_samples=2, eval_aleatoric_samples=2).eval()
    m5 = CAResNetUD(variant="m5", eval_mc_samples=2, eval_aleatoric_samples=2).eval()
    with torch.no_grad():
        g4 = m4.forward_with_uncertainty(x)["gate_weight"]
        g5 = m5.forward_with_uncertainty(x)["gate_weight"]
    assert torch.allclose(g4, torch.full_like(g4, 0.5))
    assert torch.all((0 <= g5) & (g5 <= 1))


@pytest.mark.parametrize("variant", ["m1", "m2", "m3", "m4", "m5"])
def test_uncertainty_decomposition_closes_for_all_variants(variant):
    model = CAResNetUD(
        variant=variant, eval_mc_samples=3, eval_aleatoric_samples=3
    ).eval()
    with torch.no_grad():
        out = model.forward_with_uncertainty(torch.randn(2, 1, 512))
    assert torch.allclose(
        out["aleatoric_uncertainty"] + out["epistemic_uncertainty"],
        out["total_uncertainty"], atol=1e-5,
    )
    if variant == "m1":
        assert torch.all(out["epistemic_uncertainty"] == 0)
    if variant == "m2":
        assert torch.all(out["aleatoric_uncertainty"] == 0)


def test_m5_uncertainty_decomposition_closes():
    model = CAResNetUD(
        variant="m5", eval_mc_samples=3, eval_aleatoric_samples=3
    ).eval()
    with torch.no_grad():
        out = model.forward_with_uncertainty(torch.randn(2, 1, 512))
    assert torch.allclose(
        out["aleatoric_uncertainty"] + out["epistemic_uncertainty"],
        out["total_uncertainty"], atol=1e-5,
    )


def test_hybrid_threshold_never_silently_rejects_everything():
    scores = np.linspace(0, 1, 100)
    correct = np.zeros(100, dtype=int)
    info = select_threshold(
        scores, correct, mode="hybrid", target_coverage=0.8,
        min_coverage=0.5, target_risk=0.05,
    )
    assert info["calib_coverage"] >= 0.5
    assert info["risk_violation"] is True
