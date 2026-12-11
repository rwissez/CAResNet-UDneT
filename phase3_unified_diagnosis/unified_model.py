"""Phase 3 Unified Classification, Uncertainty, Calibration, and Verification Engine.

Fixes E1/E2/E3 configuration drift identified in Phase 2.5:
  1. Single canonical classification model: E1_SP_ridge_g005 (All60 Coarse C=0.1,
     Order48 Missing C=0.1, Order48+SpeedProj(ridge, gamma=0.05) WB with selective
     C_wb(N)=0.1*(2400/N)) + frozen CAResNet + GAPGMPHead (W_head_2).
  2. Deterministic MAP-fitted node_wise_no_bias calibration shared identically across all variants.
  3. Antithetic M=128 sampling for hybrid_cr1_fp_null (alpha_0=10.0) + recording-coherent
     locked MC Dropout (M=128) in GAPGMPHead (LayerNorm & backbone frozen in eval()).
  4. Exact 5-class probability propagation per draw m before averaging across draws.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

P3_DIR = Path(__file__).resolve().parent
ROOT = P3_DIR.parent
for p in (
    str(ROOT),
    str(ROOT / "phase2_5_hier_soip"),
    str(ROOT / "phase1_study"),
    str(ROOT / "full_data_study"),
    str(ROOT / "024"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

from hier_soip import (  # noqa: E402
    ORDER48_COLS,
    PCOLS,
    HierSOIPPhysics,
    apply_node_wise_calibration_and_fuse,
    fit_node_wise_calibration,
    fuse_from_node_logits,
    logit_from_q2,
)
from mc_gapgmp import enable_head_dropout_only  # noqa: E402
from uncertainty_models import (  # noqa: E402
    NodeCovarianceBundle,
    SourceManifoldShiftDetector,
    compute_hierarchical_snr,
    js_divergence,
)

try:
    from windgear.models import build_model
except ImportError:
    build_model = None


def sample_antithetic_node_logits(
    bundle: NodeCovarianceBundle,
    xb: np.ndarray,
    cov_type: str = "hybrid_cr1_fp_null",
    m_samples: int = 128,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample M logits cleanly using antithetic variates (even M) for exact zero sample bias."""
    mu_z = xb @ bundle.node.theta_map
    if cov_type == "MAP_det":
        z_draws = np.repeat(mu_z[None, :], m_samples, axis=0)
        return mu_z, np.zeros_like(mu_z), z_draws
    if m_samples % 2 != 0:
        raise ValueError(f"m_samples must be even for antithetic sampling, got {m_samples}")

    cov = bundle.covs[cov_type]
    var_z = np.clip(np.einsum("ni,ij,nj->n", xb, cov, xb), 0.0, None)
    sigma_z = np.sqrt(var_z)
    fac = bundle.factors[cov_type]

    rng = np.random.default_rng(seed)
    half = m_samples // 2
    xi_half = rng.standard_normal(size=(half, fac.shape[1]))
    xi = np.concatenate([xi_half, -xi_half], axis=0)
    thetas = bundle.node.theta_map[None, :] + xi @ fac.T
    z_draws = thetas @ xb.T
    return mu_z, sigma_z, z_draws


@torch.no_grad()
def predict_w2_det_and_locked_mc(
    head: nn.Module,
    pooled: torch.Tensor | np.ndarray,
    device: torch.device,
    m_samples: int = 128,
    seed: int = 0,
    lock_mask_across_windows: bool = True,
    eps: float = 1e-12,
) -> dict[str, np.ndarray]:
    """Run deterministic & recording-coherent locked MC Dropout on pooled [N, 384] GAP+GMP features.

    When lock_mask_across_windows=True (default, mathematically coherent recording posterior),
    each draw m=1..M applies ONE fixed Dropout(p) weight mask across ALL windows of the batch,
    representing a single stochastic model realization theta^(m).
    LayerNorm(384) remains strictly in eval() mode throughout.
    """
    if isinstance(pooled, np.ndarray):
        p_tens = torch.from_numpy(np.asarray(pooled, dtype=np.float32))
    else:
        p_tens = pooled.float()

    head = head.to(device).eval()
    ln: nn.LayerNorm = head.classifier[0]
    drop: nn.Dropout = head.classifier[1]
    fc: nn.Linear = head.classifier[2]
    assert not ln.training
    p_drop = float(drop.p)
    scale = 1.0 / max(1.0 - p_drop, 1e-12)

    n = len(p_tens)
    normed_chunks = []
    logits_det_chunks = []
    for xb in p_tens.split(4096):
        xb_d = xb.to(device)
        nx = ln(xb_d)
        normed_chunks.append(nx)
        logits_det_chunks.append(fc(nx).float().cpu().numpy())

    logits_det = np.concatenate(logits_det_chunks, axis=0)
    normed_all = torch.cat(normed_chunks, dim=0)  # [N, 384]

    z_d = logits_det - logits_det.max(axis=1, keepdims=True)
    q_det = np.exp(z_d) / np.exp(z_d).sum(axis=1, keepdims=True)
    q_det = np.clip(q_det, eps, 1.0)
    q_det /= q_det.sum(axis=1, keepdims=True)
    dz_det = logit_from_q2(q_det, eps=eps)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    w_weight = fc.weight  # [2, 384]
    w_bias = fc.bias      # [2]
    logits_m = np.zeros((m_samples, n, 2), dtype=np.float64)

    if lock_mask_across_windows:
        # Locked Bernoulli mask per parameter draw m, shared across all N windows in recording
        masks = (torch.rand((m_samples, normed_all.shape[1]), generator=gen) >= p_drop).to(normed_all.dtype) * scale
        masks = masks.to(device)
        # Process windows in chunks while reusing exact same M masks
        for start in range(0, n, 4096):
            end = min(start + 4096, n)
            x_c = normed_all[start:end]  # [B, 384]
            for m in range(m_samples):
                xm = x_c * masks[m : m + 1]
                logits_m[m, start:end] = (xm @ w_weight.T + w_bias).float().cpu().numpy()
    else:
        # Independent per-window MC masks (only used in mathematical unit comparison vs locked!)
        enable_head_dropout_only(head)
        assert not ln.training and drop.training
        torch.manual_seed(seed)
        for m in range(m_samples):
            logits_m[m] = np.concatenate(
                [fc(drop(normed_all[i : i + 4096])).float().cpu().numpy() for i in range(0, n, 4096)],
                axis=0,
            )
        head.eval()

    z_m = logits_m - logits_m.max(axis=2, keepdims=True)
    q_m = np.exp(z_m) / np.exp(z_m).sum(axis=2, keepdims=True)
    q_m = np.clip(q_m, eps, 1.0)
    q_m /= q_m.sum(axis=2, keepdims=True)
    dz_m = logit_from_q2(q_m, eps=eps)  # [M, N]

    q_mean = q_m.mean(axis=0)
    q_mean = np.clip(q_mean, eps, 1.0)
    q_mean /= q_mean.sum(axis=1, keepdims=True)

    h_tot = -(q_mean * np.log(q_mean)).sum(axis=1)
    h_cond = -(q_m * np.log(q_m)).sum(axis=2).mean(axis=0)
    return {
        "q_det": q_det,
        "dz_det": dz_det,
        "q_mean": q_mean,
        "q_samples": q_m,
        "dz_samples": dz_m,
        "u_epi_g2": np.clip(h_tot - h_cond, 0.0, None),
        "sigma_z_g2": dz_m.std(axis=0),
    }


def propagate_and_summarize(
    zc_m: np.ndarray,
    zm_m: np.ndarray,
    zw_m: np.ndarray,
    zg2_m: np.ndarray,
    mu_c: np.ndarray,
    sig_c: np.ndarray,
    mu_m: np.ndarray,
    sig_m: np.ndarray,
    mu_w: np.ndarray,
    sig_w: np.ndarray,
    mu_g2: np.ndarray,
    sig_g2: np.ndarray,
    cal: dict[str, float],
    eps: float = 1e-12,
) -> dict[str, np.ndarray]:
    """Exact draw-by-draw hierarchical propagation -> mean posterior + entropy + MI + dispersion + SNR_z."""
    p_m = apply_node_wise_calibration_and_fuse(zc_m, zm_m, zw_m, zg2_m, cal)
    p_m = np.clip(p_m, eps, 1.0)
    p_m /= p_m.sum(axis=-1, keepdims=True)

    p_mean = p_m.mean(axis=0)
    p_mean = np.clip(p_mean, eps, 1.0)
    p_mean /= p_mean.sum(axis=1, keepdims=True)

    h_tot = -(p_mean * np.log(p_mean)).sum(axis=1)
    h_cond = -(p_m * np.log(p_m)).sum(axis=2).mean(axis=0)
    u_epi = np.clip(h_tot - h_cond, 0.0, None)

    # Parameter-induced predictive dispersion: RMS std across draws of class probabilities (and std of predicted class prob)
    p_std_all = np.sqrt(np.clip(p_m.var(axis=0).sum(axis=1), 0.0, None))
    pred = p_mean.argmax(axis=1)
    p_pred_std = p_m.std(axis=0)[np.arange(len(pred)), pred]

    sig_z_hier = np.sqrt(
        p_mean[:, [1, 2, 4]].sum(axis=1) * (sig_c / cal["T_coarse"]) ** 2
        + (p_mean[:, 1] + p_mean[:, 4]) * (sig_w / cal["T_wb"]) ** 2
        + p_mean[:, [0, 3]].sum(axis=1) * (sig_g2 / cal["T_g2"]) ** 2
    )
    snr_z = compute_hierarchical_snr(
        p_mean,
        mu_c / cal["T_coarse"], sig_c / cal["T_coarse"],
        mu_m / cal["T_miss"], sig_m / cal["T_miss"],
        mu_w / cal["T_wb"], sig_w / cal["T_wb"],
        mu_g2 / cal["T_g2"], sig_g2 / cal["T_g2"],
    )
    return {
        "p_m": p_m,
        "p_mean": p_mean,
        "pred": pred,
        "h_pred": h_tot,
        "u_epi": u_epi,
        "p_disp_rms": p_std_all,
        "p_pred_std": p_pred_std,
        "sigma_z": sig_z_hier,
        "snr_z": snr_z,
    }


def reliability_bins_table(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> list[dict]:
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=int)
    conf = p.max(axis=1)
    corr = (p.argmax(axis=1) == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        m = (conf >= lo) & (conf <= hi if b == n_bins - 1 else conf < hi)
        cnt = int(m.sum())
        rows.append({
            "bin_idx": b,
            "bin_low": round(float(lo), 2),
            "bin_high": round(float(hi), 2),
            "count": cnt,
            "mean_conf": np.nan if cnt == 0 else round(float(conf[m].mean()), 5),
            "acc": np.nan if cnt == 0 else round(float(corr[m].mean()), 5),
            "gap": np.nan if cnt == 0 else round(float(abs(corr[m].mean() - conf[m].mean())), 5),
        })
    return rows


def build_unified_physics(ridge_gamma: float = 0.05) -> HierSOIPPhysics:
    """Canonical Phase 3 physical classifier configuration (matches Phase 2.5 E1_SP_ridge_g005)."""
    return HierSOIPPhysics(
        c_ref_coarse=0.1,
        c_ref_miss=0.1,
        c_ref_wb=0.1,
        scale_inv_coarse=False,
        scale_inv_miss=False,
        scale_inv_wb=True,
        wb_bandnorm="none",
        wb_speedproj="speed_resid_ridge",
        wb_ridge_gamma=float(ridge_gamma),
    )
