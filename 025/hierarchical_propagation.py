"""Branch 025 joint hierarchical MC propagation through frozen 024/E2b Phi_E2b."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
_DIR_024 = _ROOT / "024"
for _p in (str(_ROOT), str(_DIR_024)):
    if _p not in sys.path:
        sys.path.insert(0, str(_p))

from routing_factorized import branch_disagreement, factorized_posterior  # noqa: E402
from windgear.uncertainty.scores import entropy_from_probs  # noqa: E402


def propagate_joint_hierarchical(
    p_w_samples: np.ndarray,
    p_p_samples: np.ndarray,
    q_wb_samples: np.ndarray,
    u_alea_w: np.ndarray | None = None,
    u_alea_p: np.ndarray | None = None,
    eps: float = 1e-12,
) -> dict[str, np.ndarray]:
    """Propagate M coupled draws through Phi_E2b preserving branch covariance.

    Inputs:
      p_w_samples  [M, N, 5]
      p_p_samples  [M, N, 5]
      q_wb_samples [M, N]
    """
    pw = np.asarray(p_w_samples, dtype=np.float64)
    pp = np.asarray(p_p_samples, dtype=np.float64)
    qw = np.asarray(q_wb_samples, dtype=np.float64)
    m_count, n, k = pw.shape
    if pp.shape != (m_count, n, k) or qw.shape != (m_count, n):
        raise ValueError(f"Mismatched MC draw shapes: W={pw.shape}, P={pp.shape}, WB={qw.shape}")

    p_hier_m = np.zeros((m_count, n, 5), dtype=np.float64)
    for m in range(m_count):
        p_hier_m[m] = factorized_posterior(pw[m], pp[m], q_wear=qw[m], eps=eps)

    p_hier_mean = np.clip(p_hier_m.mean(axis=0), eps, 1.0)
    p_hier_mean /= p_hier_mean.sum(axis=1, keepdims=True)

    # Hierarchical BALD epistemic uncertainty and mean draw entropy
    h_total_hier = entropy_from_probs(p_hier_mean)
    h_cond_hier = np.mean([entropy_from_probs(p_hier_m[m]) for m in range(m_count)], axis=0)
    u_epi_hier = np.clip(h_total_hier - h_cond_hier, 0.0, None)
    v_epi_hier = np.sum(np.var(p_hier_m, axis=0), axis=1)

    # Branch disagreement D_JS between mean MC W and P
    pw_mean = np.clip(pw.mean(axis=0), eps, 1.0)
    pw_mean /= pw_mean.sum(axis=1, keepdims=True)
    pp_mean = np.clip(pp.mean(axis=0), eps, 1.0)
    pp_mean /= pp_mean.sum(axis=1, keepdims=True)
    d_js = branch_disagreement(pw_mean, pp_mean, eps=eps)["js"]

    # Measure interaction covariance contribution Delta_inter by comparing coupled vs permutation-decoupled draws
    rng = np.random.default_rng(0)
    perm_idx = rng.permutation(m_count)
    p_indep_m = np.zeros_like(p_hier_m)
    for m in range(m_count):
        p_indep_m[m] = factorized_posterior(pw[m], pp[m], q_wear=qw[perm_idx[m]], eps=eps)
    delta_inter = np.sum(np.var(p_hier_m, axis=0), axis=1) - np.sum(np.var(p_indep_m, axis=0), axis=1)

    # Also compute Cov(g_14, q_wb) per sample for verification
    g14_m = pp[:, :, 1] + pp[:, :, 4]  # [M, N]
    cov_g14_q = np.mean((g14_m - g14_m.mean(axis=0, keepdims=True)) * (qw - qw.mean(axis=0, keepdims=True)), axis=0)

    # Normalized 7-D uncertainty feature vector u(x) [N, 7] for 025-C2 refiner & diagnostics
    u_epi_w_raw = np.clip(
        entropy_from_probs(pw_mean) - np.mean([entropy_from_probs(pw[m]) for m in range(m_count)], axis=0),
        0.0,
        None,
    )
    u_epi_p_raw = np.clip(
        entropy_from_probs(pp_mean) - np.mean([entropy_from_probs(pp[m]) for m in range(m_count)], axis=0),
        0.0,
        None,
    )
    u_aw = np.zeros(n, dtype=np.float64) if u_alea_w is None else np.asarray(u_alea_w, dtype=np.float64)
    u_ap = np.zeros(n, dtype=np.float64) if u_alea_p is None else np.asarray(u_alea_p, dtype=np.float64)
    sigma_wb = np.std(qw, axis=0)
    u_vec = np.stack(
        [
            u_epi_w_raw,
            u_aw,
            u_epi_p_raw,
            u_ap,
            sigma_wb,
            d_js,
            h_total_hier / np.log(5.0),
        ],
        axis=1,
    )

    return {
        "p_hier_samples": p_hier_m,     # [M, N, 5]
        "p_hier_mean": p_hier_mean,     # [N, 5]
        "h_total_hier": h_total_hier,   # [N]
        "h_cond_hier": h_cond_hier,     # [N]
        "u_epi_hier": u_epi_hier,       # [N]
        "v_epi_hier": v_epi_hier,       # [N]
        "d_js": d_js,                   # [N]
        "delta_inter": delta_inter,     # [N]
        "cov_g14_q": cov_g14_q,         # [N]
        "u_vec": u_vec,                 # [N, 7]
        "pw_mean": pw_mean,             # [N, 5]
        "pp_mean": pp_mean,             # [N, 5]
    }
