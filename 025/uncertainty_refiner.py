"""Branch 025 bounded zero-init 3-axis residual log-probability refiner + calib T_post."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_ROOT = Path(__file__).resolve().parents[1]
_DIR_024 = _ROOT / "024"
for _p in (str(_ROOT), str(_DIR_024)):
    if _p not in sys.path:
        sys.path.insert(0, str(_p))

from routing_factorized import apply_temperature, fit_post_temperature  # noqa: E402

# Fixed 3x5 interpretable residual basis A_axes from 025/MATHEMATICAL_DERIVATION.md:
# Row 0: G2 vs G1 group adjustment [-0.5, +0.5, +0.5, -0.5, +0.5]
# Row 1: healthy vs root_crack      [+0.5,  0.0,  0.0, -0.5,  0.0]
# Row 2: broken vs wear             [ 0.0, -0.5,  0.0,  0.0, +0.5]
_A_AXES_NP = np.array(
    [
        [-0.5, 0.5, 0.5, -0.5, 0.5],
        [0.5, 0.0, 0.0, -0.5, 0.0],
        [0.0, -0.5, 0.0, 0.0, 0.5],
    ],
    dtype=np.float32,
)


class UncertaintyRefiner(nn.Module):
    """Bounded zero-init residual refiner operating on log(p_hier) + u(x)."""

    def __init__(self, gamma_max: float = 0.5) -> None:
        super().__init__()
        self.gamma_max = float(gamma_max)
        self.register_buffer("a_axes", torch.from_numpy(_A_AXES_NP))  # [3, 5]
        self.register_buffer("u_scale", torch.ones(7, dtype=torch.float32))

        self.w_gamma = nn.Parameter(torch.full((7,), -1.0, dtype=torch.float32))
        self.b_gamma = nn.Parameter(torch.tensor(-2.0, dtype=torch.float32))

        self.mlp = nn.Sequential(
            nn.Linear(17, 16),
            nn.Tanh(),
            nn.Linear(16, 3),
        )
        # Strict zero-init on output layer -> exact identity preservation at init
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def set_u_scale(self, u_src: np.ndarray) -> None:
        q95 = np.percentile(np.asarray(u_src, dtype=np.float32), 95, axis=0)
        q95 = np.maximum(q95, 1e-4)
        self.u_scale.copy_(torch.from_numpy(q95))

    def _norm_u(self, u: torch.Tensor) -> torch.Tensor:
        return torch.clamp(u / self.u_scale[None, :], 0.0, 1.0)

    def forward(
        self,
        ell_base: torch.Tensor,  # [N, 5]
        u_raw: torch.Tensor,     # [N, 7]
        ell_w: torch.Tensor,     # [N, 5]
        ell_p: torch.Tensor,     # [N, 5]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u_norm = self._norm_u(u_raw)
        w_pos = F.softplus(self.w_gamma)
        gate_logit = torch.matmul(u_norm, w_pos) + self.b_gamma
        gamma = self.gamma_max * torch.sigmoid(gate_logit)  # [N]

        feats = torch.cat([u_norm, ell_w / 10.0, ell_p / 10.0], dim=1)  # [N, 17]
        delta = self.mlp(feats)  # [N, 3]
        shift = torch.matmul(delta, self.a_axes)  # [N, 5]
        ell_tilde = ell_base + gamma[:, None] * shift
        probs = F.softmax(ell_tilde, dim=-1)
        return probs, gamma, delta


def train_uncertainty_refiner(
    p_hier_src: np.ndarray,
    u_vec_src: np.ndarray,
    pw_src: np.ndarray,
    pp_src: np.ndarray,
    y_src: np.ndarray,
    gamma_max: float = 0.5,
    epochs: int = 40,
    lr: float = 5e-4,
    lam_delta: float = 1e-2,
    lam_weight: float = 1e-3,
    seed: int = 0,
    eps: float = 1e-12,
) -> UncertaintyRefiner:
    """Train UncertaintyRefiner strictly on source_oof (4-speed OOF predictions)."""
    torch.manual_seed(seed)
    model = UncertaintyRefiner(gamma_max=gamma_max)
    model.set_u_scale(u_vec_src)

    ell_b = torch.from_numpy(np.log(np.clip(p_hier_src, eps, 1.0)).astype(np.float32))
    u_t = torch.from_numpy(np.asarray(u_vec_src, dtype=np.float32))
    ell_w = torch.from_numpy(np.log(np.clip(pw_src, eps, 1.0)).astype(np.float32))
    ell_p = torch.from_numpy(np.log(np.clip(pp_src, eps, 1.0)).astype(np.float32))
    y_t = torch.from_numpy(np.asarray(y_src, dtype=np.int64))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=lam_weight)
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        probs, _, delta = model(ell_b, u_t, ell_w, ell_p)
        nll = F.nll_loss(torch.log(torch.clamp(probs, eps, 1.0)), y_t)
        reg = lam_delta * torch.mean(torch.sum(delta**2, dim=1))
        loss = nll + reg
        loss.backward()
        opt.step()

    model.eval()
    return model


@torch.no_grad()
def apply_refiner_to_mc_draws(
    refiner: UncertaintyRefiner,
    p_hier_samples: np.ndarray,  # [M, N, 5]
    u_vec: np.ndarray,           # [N, 7]
    pw_mean: np.ndarray,         # [N, 5]
    pp_mean: np.ndarray,         # [N, 5]
    eps: float = 1e-12,
) -> np.ndarray:
    """Apply residual correction delta(u, ell_W, ell_P) consistently to all M MC draws."""
    m_count, n, _ = p_hier_samples.shape
    u_t = torch.from_numpy(np.asarray(u_vec, dtype=np.float32))
    ell_w = torch.from_numpy(np.log(np.clip(pw_mean, eps, 1.0)).astype(np.float32))
    ell_p = torch.from_numpy(np.log(np.clip(pp_mean, eps, 1.0)).astype(np.float32))

    # Mean shift vector from refiner
    refiner.eval()
    p_mean_base = np.clip(p_hier_samples.mean(axis=0), eps, 1.0)
    ell_base = torch.from_numpy(np.log(p_mean_base).astype(np.float32))
    _, gamma, delta = refiner(ell_base, u_t, ell_w, ell_p)
    shift_np = (gamma[:, None] * torch.matmul(delta, refiner.a_axes)).cpu().numpy().astype(np.float64)

    out = np.zeros_like(p_hier_samples, dtype=np.float64)
    for m in range(m_count):
        ell_m = np.log(np.clip(p_hier_samples[m], eps, 1.0)) + shift_np
        ell_m -= ell_m.max(axis=1, keepdims=True)
        e = np.exp(ell_m)
        out[m] = e / np.sum(e, axis=1, keepdims=True)
    return out


def calibrate_mc_draws_on_calib(
    p_samples_cal: np.ndarray,
    y_cal: np.ndarray,
    p_samples_dict: dict[str, np.ndarray],
) -> tuple[float, dict[str, np.ndarray]]:
    """Fit single scalar T_post on calib mean posterior, then apply to every MC draw."""
    p_mean_cal = np.clip(p_samples_cal.mean(axis=0), 1e-12, 1.0)
    p_mean_cal /= p_mean_cal.sum(axis=1, keepdims=True)
    t_post = float(fit_post_temperature(p_mean_cal, y_cal))

    calibrated: dict[str, np.ndarray] = {}
    for split, arr in p_samples_dict.items():
        out = np.zeros_like(arr, dtype=np.float64)
        for m in range(arr.shape[0]):
            out[m] = apply_temperature(arr[m], t_post)
        calibrated[split] = out
    return t_post, calibrated
