"""核心模块的单元测试。

python -m pytest tests -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from windgear.data.windowing import make_windows  # noqa: E402
from windgear.models import build_model, count_parameters  # noqa: E402
from windgear.models.caresnet import eca_kernel_size  # noqa: E402
from windgear.uncertainty.decision import select_threshold  # noqa: E402
from windgear.uncertainty.metrics import (  # noqa: E402
    aurc, auroc_error, calibration_metrics, classification_metrics,
    risk_coverage_curve, selective_metrics,
)
from windgear.uncertainty.scores import (  # noqa: E402
    entropy_from_probs, softmax_np, uncertainty_score,
)
from windgear.uncertainty.temperature import fit_temperature  # noqa: E402


# --------------------------------------------------------------------------- #
# 数据
# --------------------------------------------------------------------------- #
def test_windowing_count_and_shape():
    x = np.random.default_rng(0).standard_normal((2, 5000)).astype(np.float32)
    w = make_windows(x, 1024, 512, normalize="none")
    assert w.shape[0] == (5000 - 1024) // 512 + 1
    assert w.shape[1:] == (2, 1024)


def test_windowing_short_signal_padded():
    x = np.random.default_rng(0).standard_normal(300).astype(np.float32)
    w = make_windows(x, 1024, 512, normalize="none")
    assert w.shape == (1, 1, 1024)


def test_windowing_normalization_unit_std():
    x = np.random.default_rng(1).standard_normal((1, 8000)).astype(np.float32) * 7 + 3
    w = make_windows(x, 1024, 512, normalize="per_window_std")
    assert np.allclose(w.std(axis=2), 1.0, atol=1e-4)
    assert np.allclose(w.mean(axis=2), 0.0, atol=1e-4)


def test_windowing_max_windows():
    x = np.random.default_rng(1).standard_normal((1, 100000)).astype(np.float32)
    w = make_windows(x, 2048, 512, max_windows=17)
    assert w.shape[0] == 17


# --------------------------------------------------------------------------- #
# 模型
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", ["cnn1d", "resnet1d", "caresnet"])
def test_model_forward_shape(name):
    m = build_model(name, in_channels=1, num_classes=5)
    out = m(torch.randn(3, 1, 2048))
    assert out.shape == (3, 5)
    assert count_parameters(m) > 1000


def test_caresnet_dual_channel():
    m = build_model("caresnet", in_channels=2, num_classes=5, head="gap")
    assert m(torch.randn(2, 2, 2048)).shape == (2, 5)


def test_eca_kernel_matches_official_formula():
    # 官方: k = int(|log2(C)+1|/2)，偶数则 +1
    assert eca_kernel_size(16) == 3
    assert eca_kernel_size(32) == 3
    assert eca_kernel_size(64) == 3
    assert eca_kernel_size(8) == 3


def test_caresnet_channel_concat():
    from windgear.models.caresnet import ResECABlock
    blk = ResECABlock(16, 16)
    assert blk(torch.randn(2, 16, 64)).shape[1] == 32


# --------------------------------------------------------------------------- #
# 温度缩放
# --------------------------------------------------------------------------- #
def _overconfident_logits(n=4000, k=5, seed=0, scale=3.0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, k, n)
    logits = rng.standard_normal((n, k))
    logits[np.arange(n), y] += 1.2          # 有一定可分性
    return logits * scale, y


def test_temperature_reduces_nll_without_changing_argmax():
    logits, y = _overconfident_logits()
    T = fit_temperature(logits, y)
    assert T > 1.0
    p0 = softmax_np(logits, 1.0)
    p1 = softmax_np(logits, T)
    assert np.array_equal(p0.argmax(1), p1.argmax(1))  # 准确率不变
    assert calibration_metrics(p1, y)["nll"] < calibration_metrics(p0, y)["nll"]


def test_temperature_handles_underconfident():
    logits, y = _overconfident_logits(scale=0.2)
    assert fit_temperature(logits, y) < 1.0


# --------------------------------------------------------------------------- #
# 指标
# --------------------------------------------------------------------------- #
def test_entropy_uniform_and_onehot():
    p = np.array([[0.2] * 5, [1.0, 0, 0, 0, 0]])
    e = entropy_from_probs(p)
    assert np.isclose(e[0], np.log(5), atol=1e-6)
    assert np.isclose(e[1], 0.0, atol=1e-6)


def test_perfect_prediction_metrics():
    p = np.eye(5)[np.array([0, 1, 2, 3, 4])]
    y = np.array([0, 1, 2, 3, 4])
    m = calibration_metrics(p, y, bins=5)
    assert np.isclose(m["ece"], 0.0, atol=1e-9)
    assert np.isclose(m["nll"], 0.0, atol=1e-9)
    assert np.isclose(m["brier"], 0.0, atol=1e-9)


def test_classification_metrics():
    y = np.array([0, 1, 2, 2])
    pred = np.array([0, 2, 2, 2])
    m = classification_metrics(y, pred, 3)
    assert m["accuracy"] == 0.75
    assert m["confusion_matrix"].shape == (3, 3)


def test_risk_coverage_and_aurc():
    correct = np.array([1, 1, 0, 1, 0])
    unc = np.array([0.1, 0.2, 0.9, 0.3, 0.8])
    cov, risk = risk_coverage_curve(unc, correct)
    assert cov[0] == 0.2 and risk[0] == 0.0
    assert np.isclose(risk[-1], 0.4)
    assert aurc(unc, correct) > 0


def test_auroc_error_perfect_separation():
    correct = np.array([1, 1, 1, 0, 0])
    unc = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    assert np.isclose(auroc_error(unc, correct), 1.0)


def test_uncertainty_methods_monotone():
    probs = np.array([[0.9, 0.1], [0.6, 0.4], [0.5, 0.5]])
    e = uncertainty_score(probs, "entropy")
    m = uncertainty_score(probs, "msp")
    assert np.all(np.diff(e) > 0)
    assert np.all(np.diff(m) > 0)


# --------------------------------------------------------------------------- #
# 决策
# --------------------------------------------------------------------------- #
def test_threshold_coverage_mode():
    rng = np.random.default_rng(0)
    scores = rng.random(1000)
    correct = (scores < 0.7).astype(int)
    info = select_threshold(scores, correct, mode="coverage", target_coverage=0.8)
    assert abs(info["calib_coverage"] - 0.8) < 0.01
    sel = selective_metrics(scores, correct, info["threshold"])
    assert abs(sel["coverage"] - 0.8) < 0.01


def test_threshold_risk_mode_is_conservative():
    rng = np.random.default_rng(1)
    scores = rng.random(3000)
    correct = (scores < 0.5).astype(int)
    info = select_threshold(scores, correct, mode="risk", target_risk=0.1)
    assert info["calib_risk"] <= 0.15


# --------------------------------------------------------------------------- #
# 两阶段评估（校准集拟合 → 测试集/跨工况集复用）
# --------------------------------------------------------------------------- #
def test_two_stage_calibration_reuse():
    import copy

    from windgear.config import DEFAULT_CONFIG
    from windgear.uncertainty.evaluator import evaluate_split, fit_calibration

    cfg = copy.deepcopy(DEFAULT_CONFIG)
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(2000, 5)).astype(np.float32)
    y = logits.argmax(axis=1)
    flip = rng.random(len(y)) < 0.2
    y[flip] = rng.integers(0, 5, int(flip.sum()))

    ctx = fit_calibration(logits, y, cfg)
    assert ctx["temperature"] > 0
    assert 0.0 <= ctx["threshold"]["calib_coverage"] <= 1.0

    ev = evaluate_split(logits, y, cfg, ctx)
    assert ev["V2"]["temperature"] == pytest.approx(ctx["temperature"])
    assert 0.0 <= ev["selective"]["coverage"] <= 1.0
    # 温度缩放不改变 argmax：V0 与 V2 的准确率必须相同
    assert ev["V2"]["accuracy"] == pytest.approx(ev["V0"]["accuracy"])
    # 跨工况集复用同一套参数，温度不应被重新拟合
    ev_ood = evaluate_split(logits, y, cfg, ctx)
    assert ev_ood["V2"]["temperature"] == pytest.approx(ctx["temperature"])


# --------------------------------------------------------------------------- #
# 论文启发的校准与认知不确定性
# --------------------------------------------------------------------------- #
def test_ece_temperature_reduces_overconfidence():
    from windgear.uncertainty.calibration import (
        Calibrator, evaluate_calibrator, fit_temperature_ece, fit_temperature_nll,
    )

    rng = np.random.default_rng(3)
    logits = rng.normal(size=(1500, 5)).astype(np.float32)
    y = logits.argmax(axis=1)
    flip = rng.random(len(y)) < 0.25
    y[flip] = rng.integers(0, 5, int(flip.sum()))
    over = logits * 8.0                      # 人为制造过度自信（置信度 0.90 > 准确率 0.81）

    before = evaluate_calibrator(Calibrator(), over, y, bins=15)
    cal = fit_temperature_ece(over, y)
    after = evaluate_calibrator(cal, over, y, bins=15)
    assert cal.temperature > 1.0
    assert after["ece"] < before["ece"]
    assert fit_temperature_nll(over, y).temperature > 1.0


def test_bcts_returns_per_class_bias_and_keeps_nll():
    from windgear.uncertainty.calibration import (
        Calibrator, evaluate_calibrator, fit_bcts,
    )

    rng = np.random.default_rng(4)
    logits = rng.normal(size=(1200, 5)).astype(np.float32)
    y = logits.argmax(axis=1)
    flip = rng.random(len(y)) < 0.2
    y[flip] = rng.integers(0, 5, int(flip.sum()))

    cal = fit_bcts(logits, y, objective="nll")
    assert cal.bias is not None and cal.bias.shape == (5,)
    nll_before = evaluate_calibrator(Calibrator(), logits, y)["nll"]
    nll_after = evaluate_calibrator(cal, logits, y)["nll"]
    assert nll_after <= nll_before + 1e-6


def test_epistemic_decomposition_nonnegative():
    from windgear.uncertainty.epistemic import decompose

    rng = np.random.default_rng(5)
    p = rng.dirichlet(np.ones(5), size=(8, 300)).astype(np.float32)
    dec = decompose(p)
    assert dec["epistemic"].shape == (300,)
    assert np.all(dec["epistemic"] >= -1e-6)
    assert np.all(dec["total"] >= dec["aleatoric"] - 1e-6)
    assert np.allclose(dec["total"] - dec["aleatoric"], dec["epistemic"], atol=1e-6)


def test_gated_refiner_starts_as_identity():
    import torch

    from windgear.refiner import GatedRefiner, features_from_logits

    torch.manual_seed(0)
    logits = torch.randn(4, 24, 5)
    feat = torch.as_tensor(features_from_logits(logits.numpy()))
    model = GatedRefiner(feat.shape[-1], 5).eval()
    with torch.no_grad():
        out = model(feat, logits)
    # 零初始化残差头 => 初始输出应等于原 logits
    assert out.shape == logits.shape
    assert torch.allclose(out, logits, atol=1e-6)
