"""Unit tests verifying Phase 1 mathematical invariants (runnable in CPU sandbox)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PHASE1_DIR = Path(__file__).resolve().parents[1]
ROOT = PHASE1_DIR.parent
for p in (str(ROOT), str(PHASE1_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from mc_gapgmp import HEADS027, enable_head_dropout_only, predict_gapgmp_det_and_mc  # noqa: E402
from physics_models import (  # noqa: E402
    ORDER48_COLS,
    PCOLS,
    BinaryTaskBayesianModel,
    IDHierPhysModel,
    compute_icc_neff,
    fuse_hierarchical_5class,
)


def _make_synthetic_df(n_files: int = 8, win_per_file: int = 50, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    speeds = [20.0, 25.0, 30.0, 35.0]
    classes = [0, 1, 2, 3, 4]
    for fi in range(n_files):
        cls = classes[fi % 5]
        spd = speeds[(fi // 2) % 4]
        file_shift = rng.normal(0.0, 0.5, size=60)
        for wi in range(win_per_file):
            vals = np.exp(0.2 * cls + file_shift + rng.normal(0.0, 0.4, size=60))
            row = {"file": f"F{fi}.MAT", "speed": spd, "y_true": cls}
            for c, v in zip(PCOLS, vals):
                row[c] = float(v)
            rows.append(row)
    return pd.DataFrame(rows)


def test_icc_neff_and_c_scale_invariance():
    df1 = _make_synthetic_df(n_files=10, win_per_file=40, seed=1)
    df3 = pd.concat([df1, df1, df1], ignore_index=True)

    y1 = np.isin(df1["y_true"].to_numpy(), (1, 4)).astype(int)
    m14_1 = np.isin(df1["y_true"].to_numpy(), (1, 4))
    sub1 = df1.loc[m14_1].reset_index(drop=True)
    sub3 = pd.concat([sub1, sub1, sub1], ignore_index=True)
    yb1 = (sub1["y_true"].to_numpy() == 4).astype(int)
    yb3 = (sub3["y_true"].to_numpy() == 4).astype(int)

    m_a = BinaryTaskBayesianModel(ORDER48_COLS, c_ref=0.1, n_ref=len(sub1), balanced=True).fit(sub1, yb1)
    m_b = BinaryTaskBayesianModel(ORDER48_COLS, c_ref=0.1, n_ref=len(sub1), balanced=True).fit(sub3, yb3)

    # Exact regularization invariance under exact window replication
    assert np.max(np.abs(m_a.theta_map - m_b.theta_map)) < 1e-6

    # Cluster Sandwich CR1 must also be strictly invariant under replication
    assert np.allclose(m_a.covs["cluster_cr1"], m_b.covs["cluster_cr1"], atol=1e-5, rtol=1e-4)

    # Neff must remain close across k=3 replication (bounded by F/ICC asymptote, NOT 3x)
    assert abs(m_b.n_eff_icc - m_a.n_eff_icc) / max(m_a.n_eff_icc, 1.0) < 0.08
    # And sigma_z under Neff-Laplace must not shrink by sqrt(3)
    ra = m_a.predict_with_uncertainty(sub1, cov_type="neff_laplace", m_samples=10)
    rb = m_b.predict_with_uncertainty(sub1, cov_type="neff_laplace", m_samples=10)
    assert np.allclose(ra["sigma_z"], rb["sigma_z"], rtol=0.08)


def test_covariance_psd_and_loso_rank():
    df = _make_synthetic_df(n_files=20, win_per_file=60, seed=7)
    m14 = np.isin(df["y_true"].to_numpy(), (1, 4))
    sub = df.loc[m14].reset_index(drop=True)
    yb = (sub["y_true"].to_numpy() == 4).astype(int)
    mod = BinaryTaskBayesianModel(ORDER48_COLS, c_ref=0.1, n_ref=len(sub), balanced=True).fit(sub, yb)

    for cname in ("naive_laplace", "neff_laplace", "cluster_cr1", "loso_jackknife", "neff_plus_loso"):
        cov = mod.covs[cname]
        eigs = np.linalg.eigvalsh(cov)
        assert eigs.min() >= -1e-10, f"{cname} not PSD: min_eig={eigs.min()}"
        # Verify factor @ factor.T == cov
        fac = mod.factors[cname]
        if cname not in ("naive_laplace", "neff_laplace"):
            assert np.allclose(fac @ fac.T, cov, atol=1e-8)
        else:
            assert np.allclose(fac @ fac.T, cov, atol=1e-6)


def test_id_hierphys_partition_consistency():
    df = _make_synthetic_df(n_files=20, win_per_file=50, seed=3)
    phys = IDHierPhysModel(c_ref=0.1, scale_invariant=True).fit(df)
    pr = phys.predict(df, cov_type="neff_laplace", m_samples=15, seed=0)
    q_w2 = np.full((len(df), 2), 0.5)
    p5 = fuse_hierarchical_5class(pr["g1_map"], pr["q_tooth_map"], q_w2)
    assert p5.shape == (len(df), 5)
    assert np.all(p5 > 0.0)
    assert np.allclose(p5.sum(axis=1), 1.0)
    assert np.allclose(p5[:, [1, 2, 4]].sum(axis=1), pr["g1_map"], atol=1e-6)

    q_w2_m = np.broadcast_to(q_w2[None, :, :], (15, len(df), 2))
    p5_m = fuse_hierarchical_5class(pr["g1_samples"], pr["q_tooth_samples"], q_w2_m)
    assert p5_m.shape == (15, len(df), 5)
    assert np.allclose(p5_m.sum(axis=2), 1.0)


def test_mc_gapgmp_head_only_dropout_and_layernorm_eval():
    torch.manual_seed(0)
    head = HEADS027.GAPGMPHead()
    pooled = torch.randn(64, 384)
    res = predict_gapgmp_det_and_mc(head, pooled, torch.device("cpu"), m_samples=20, seed=42)
    assert res["q_det"].shape == (64, 2)
    assert res["q_samples"].shape == (20, 64, 2)
    assert np.all(res["u_epi_g2"] > 0.0)
    assert np.all(res["sigma_z_g2"] > 0.0)
    # After inference, head returns cleanly to eval()
    assert not head.training
    assert not head.classifier[0].training
    assert not head.classifier[1].training
    # And when Dropout p=0, MC equals deterministic identically
    head.classifier[1].p = 0.0
    res0 = predict_gapgmp_det_and_mc(head, pooled, torch.device("cpu"), m_samples=5, seed=0)
    assert np.allclose(res0["q_mean"], res0["q_det"], atol=1e-7)
    assert np.allclose(res0["u_epi_g2"], 0.0, atol=1e-10)
