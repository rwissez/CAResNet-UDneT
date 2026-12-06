import torch

from windgear.models import build_model
from windgear.models.fem import MultiScaleFEM
from windgear.models.udl import UncertaintyDenoisingLayer1d
from windgear.models.uem import UEM1d
from windgear.models.udnet_caresnet import DiagnosisProtectionGate, UDNetCAResNet


def test_uem_returns_pointwise_finite_uncertainty_and_zero_mc1_variance():
    uem = UEM1d(feature_channels=8, signal_channels=1, mask_prob=0.2)
    feature = torch.randn(2, 8, 32)
    one = uem(feature, mc_samples=1)
    many = uem(feature, mc_samples=4)
    assert one["reconstruction"].shape == (2, 1, 32)
    assert one["aleatoric_var"].shape == one["epistemic_var"].shape == (2, 1, 32)
    assert torch.count_nonzero(one["epistemic_var"]) == 0
    assert torch.isfinite(many["total_var"]).all()
    assert (many["aleatoric_var"] > 0).all()
    assert torch.all((many["gate"] >= 0) & (many["gate"] <= 1))


def test_laplace_uem_converts_scale_to_two_b_squared_variance():
    uem = UEM1d(feature_channels=4, signal_channels=1, mask_prob=0.0,
                likelihood="laplace")
    torch.nn.init.zeros_(uem.logvar_head.weight)
    torch.nn.init.constant_(uem.logvar_head.bias, torch.log(torch.tensor(0.5)).item())
    out = uem(torch.zeros(2, 4, 16), mc_samples=1)
    assert out["likelihood"] == "laplace"
    assert torch.allclose(out["aleatoric_var"], torch.full((2, 1, 16), 0.5))
    assert torch.allclose(out["log_aleatoric_scale"],
                          torch.full((2, 1, 16), torch.log(torch.tensor(0.5))))


def test_udl_uses_explicit_gate_and_preserves_feature_shape():
    layer = UncertaintyDenoisingLayer1d(8, signal_channels=1, fem_heads=2)
    feature = torch.randn(2, 8, 32)
    updated, details = layer(feature, mc_samples=3)
    assert updated.shape == feature.shape
    expected = ((1.0 - details["gate"]) * feature
                + details["gate"] * details["enhanced_feature"])
    assert torch.allclose(updated, expected)


def test_non_residual_fem_returns_same_shape_without_implicit_skip():
    fem = MultiScaleFEM(8, num_heads=2, residual=False)
    x = torch.randn(2, 8, 32)
    y = fem(x)
    assert y.shape == x.shape
    assert not torch.equal(y, x)


def test_diagnosis_gate_monotonically_falls_back_to_raw_features():
    gate = DiagnosisProtectionGate()
    low = gate(torch.zeros(2, 1, 32))
    high = gate(torch.full((2, 1, 32), 10.0))
    assert low.shape == high.shape == (2, 1, 1)
    assert torch.all(high > low)
    assert torch.all(low > 0.5)


def test_integrated_model_keeps_reconstruction_contract_and_flatten_head():
    model = UDNetCAResNet(
        in_channels=1, num_classes=5, length=256,
        feature_channels=8, num_udl_layers=2, fem_heads=2,
        train_mc_samples=2, eval_mc_samples=3,
    )
    model.train()
    x = torch.randn(2, 1, 256)
    out = model.forward_with_details(x, mc_samples=2)
    assert out["logits"].shape == (2, 5)
    assert out["reconstruction"].shape == x.shape
    assert out["total_var"].shape == x.shape
    assert out["raw_feature"].shape == out["reconstructed_feature"].shape
    assert model.classifier.head == "flatten"
    assert model.classifier.fc.in_features > model.classifier.feature_channels
    assert torch.allclose(out["reconstruction"], x, atol=1e-6)
    out["logits"].sum().backward()
    assert model.input_projection.weight.grad is not None


def test_registry_builds_final_model_without_reusing_legacy_m5():
    model = build_model(
        "udnet_caresnet", in_channels=1, num_classes=5, length=256,
        ud_config={"feature_channels": 8, "num_udl_layers": 1, "fem_heads": 2},
    )
    assert isinstance(model, UDNetCAResNet)
    assert model(torch.randn(2, 1, 256)).shape == (2, 5)


def test_registry_propagates_laplace_likelihood_to_every_udl():
    model = build_model(
        "udnet_caresnet", in_channels=1, num_classes=5, length=64,
        ud_config={"feature_channels": 8, "num_udl_layers": 2,
                   "fem_heads": 2, "likelihood": "laplace"},
    )
    assert all(layer.uem.likelihood == "laplace" for layer in model.udl_layers)

