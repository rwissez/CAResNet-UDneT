"""Unit and contract verification tests for Branch 025."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

_ROOT = Path(__file__).resolve().parents[2]
_DIR_024 = _ROOT / "024"
_DIR_025 = _ROOT / "025"
for _p in (str(_ROOT), str(_DIR_024), str(_DIR_025)):
    if _p not in sys.path:
        sys.path.insert(0, str(_p))

from agent_decision_025 import aggregate_record_same_draw, decide_record_3way_025, fit_agent_thresholds  # noqa: E402
from hierarchical_propagation import propagate_joint_hierarchical  # noqa: E402
from mc_caresnet import MCCAResNet, mc_predict  # noqa: E402
from physics_laplace import PhysicsLaplaceModel, _load_021  # noqa: E402
from routing_factorized import factorized_posterior  # noqa: E402
from scale_head import CategoricalScaleHead, mc_softmax_nll  # noqa: E402


def test_mc_dropout_active_eval_contract():
    model = MCCAResNet(p_s2=0.10, p_s3=0.15, p_fc=0.20)
    rng = np.random.default_rng(0)
    x = rng.normal(size=(8, 1, 4096)).astype(np.float32)

    r1 = mc_predict(model, x, n_samples=1, batch_size=4, seed=0, device="cpu")
    assert np.allclose(r1["u_epi_w"], 0.0, atol=1e-12)

    r10 = mc_predict(model, x, n_samples=10, batch_size=4, seed=0, device="cpu")
    assert r10["p_samples"].shape == (10, 8, 5)
    assert np.all(r10["u_epi_w"] >= 0.0)
    # ChannelNorm (LayerNorm) modules remain in eval mode even if enabled, Dropout enabled during mc_predict
    assert not model.training


def test_categorical_scale_head_contract():
    fmap = torch.randn(6, 192, 64, requires_grad=True)
    mu = torch.randn(6, 5, requires_grad=True)
    y = torch.tensor([0, 1, 2, 3, 4, 0], dtype=torch.long)

    for dist in ("gaussian", "laplace"):
        sh = CategoricalScaleHead(192, 5)
        eta = sh(fmap)
        assert eta.shape == (6, 5)
        loss = mc_softmax_nll(mu, eta, y, n_samples=8, dist=dist)
        assert torch.isfinite(loss)
        loss.backward()
        assert mu.grad is not None and torch.isfinite(mu.grad).all()
        assert sh.fc.weight.grad is not None and torch.isfinite(sh.fc.weight.grad).all()
        mu.grad.zero_()
        fmap.grad.zero_()


def test_laplace_physics_posterior_and_zero_cov_recovery():
    pcols = _load_021().PCOLS
    rng = np.random.default_rng(1)
    n = 120
    data = {col: rng.uniform(0.1, 3.0, size=n) for col in pcols}
    data["y_true"] = np.tile(np.arange(5), n // 5)
    data["file"] = [f"f{y}.MAT" for y in data["y_true"]]
    df = pd.DataFrame(data)

    pl = PhysicsLaplaceModel(c_reg=0.1).fit(df, zero_cov_debug=False)
    assert pl.min_eig_p > 0.0
    assert pl.min_eig_wb > 0.0

    pl_zero = PhysicsLaplaceModel(c_reg=0.1).fit(df, zero_cov_debug=True)
    sm0 = pl_zero.sample_posteriors(df.iloc[:20], m_samples=5, s_jitter=0, jitter_scale=0.0)
    assert np.allclose(sm0["p_samples"][0], sm0["p_map"], atol=1e-12)
    assert np.allclose(sm0["q_wb_samples"][0], sm0["q_wb_map"], atol=1e-12)
    assert np.allclose(sm0["u_epi_p"], 0.0, atol=1e-12)


def test_joint_hierarchical_propagation_contract():
    rng = np.random.default_rng(2)
    m_cnt, n = 20, 32
    pw = rng.dirichlet(np.ones(5), size=(m_cnt, n))
    # Construct correlated P and q_wb across m draws
    pp = rng.dirichlet(np.ones(5) * 3.0, size=(m_cnt, n))
    g14 = pp[:, :, 1] + pp[:, :, 4]
    qw = np.clip(0.5 * g14 + 0.3 + rng.normal(0.0, 0.02, size=(m_cnt, n)), 0.05, 0.95)

    res = propagate_joint_hierarchical(pw, pp, qw)
    assert res["p_hier_samples"].shape == (m_cnt, n, 5)
    assert np.allclose(res["p_hier_samples"].sum(axis=2), 1.0, atol=1e-12)
    assert np.all(res["u_epi_hier"] >= 0.0)
    assert np.mean(np.abs(res["cov_g14_q"])) > 1e-6


def test_agent_3way_partition_and_zero_leakage():
    rng = np.random.default_rng(3)
    records = []
    for _ in range(10):
        pm = rng.dirichlet([10.0, 1.0, 1.0, 1.0, 1.0], size=(10, 30))
        z = np.zeros(30)
        records.append(aggregate_record_same_draw(pm, z + 0.05, z + 0.01, z + 0.02, z + 0.01, z + 0.03))
    th = fit_agent_thresholds(records[:5], records[5:])
    actions = {decide_record_3way_025(r, th)["action"] for r in records}
    assert actions.issubset({"accept", "physics_reassess", "human_review"})

    # Verify severe epistemic uncertainty routes strictly to human_review
    hi = dict(records[0])
    hi["u_epi_r"] = th["tau_epi_r"] + 1.0
    assert decide_record_3way_025(hi, th)["action"] == "human_review"
