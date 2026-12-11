"""Branch 025 Categorical ScaleHead (Gaussian & Laplace latent logit noise)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

_ROOT = Path(__file__).resolve().parents[1]
_DIR_025 = Path(__file__).resolve().parent
for _p in (str(_ROOT), str(_DIR_025)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mc_caresnet import MCCAResNet  # noqa: E402
from windgear.uncertainty.epistemic import disable_mc_dropout, enable_mc_dropout  # noqa: E402
from windgear.uncertainty.scores import entropy_from_probs  # noqa: E402


class CategoricalScaleHead(nn.Module):
    """Predicts per-class latent logit log-scale [B, 5] from GAP(feature_map)."""

    def __init__(
        self,
        channels: int = 192,
        num_classes: int = 5,
        min_logscale: float = -8.0,
        max_logscale: float = 4.0,
        init_bias: float = -3.0,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.fc = nn.Linear(channels, num_classes)
        nn.init.zeros_(self.fc.weight)
        nn.init.constant_(self.fc.bias, init_bias)
        self.min_logscale = float(min_logscale)
        self.max_logscale = float(max_logscale)

    def forward(self, feature_map: torch.Tensor) -> torch.Tensor:
        pooled = feature_map.mean(dim=-1)  # GAP -> [B, 192]
        return self.fc(self.norm(pooled)).clamp(self.min_logscale, self.max_logscale)


def sample_latent_logits(
    mu_w: torch.Tensor,
    eta: torch.Tensor,
    n_samples: int = 16,
    dist: str = "gaussian",
) -> torch.Tensor:
    """Sample [B, S, 5] latent logits around mu_w under Gaussian or Laplace noise.

    - gaussian: eta = log(sigma^2), sigma = exp(0.5 * eta)
    - laplace:  eta = log(b),       b = exp(eta), xi = -sign(u)*log(1 - 2|u|)
    """
    b_size, n_cls = mu_w.shape
    if dist == "gaussian":
        sigma = torch.exp(0.5 * eta)
        eps = torch.randn(b_size, n_samples, n_cls, device=mu_w.device, dtype=mu_w.dtype)
        return mu_w[:, None, :] + sigma[:, None, :] * eps
    if dist == "laplace":
        scale = torch.exp(eta)
        u = torch.empty(b_size, n_samples, n_cls, device=mu_w.device, dtype=mu_w.dtype).uniform_(-0.4999, 0.4999)
        xi = -torch.sign(u) * torch.log1p(-2.0 * torch.abs(u))
        return mu_w[:, None, :] + scale[:, None, :] * xi
    raise ValueError(f"Unknown latent logit distribution: {dist}")


def mc_softmax_nll(
    mu_w: torch.Tensor,
    eta: torch.Tensor,
    y: torch.Tensor,
    n_samples: int = 16,
    dist: str = "gaussian",
) -> torch.Tensor:
    """Exact categorical Monte Carlo log-likelihood loss via LogSumExp over S samples."""
    z = sample_latent_logits(mu_w, eta, n_samples=n_samples, dist=dist)  # [B, S, 5]
    log_probs = F.log_softmax(z, dim=-1)  # [B, S, 5]
    y_lp = torch.gather(log_probs, dim=-1, index=y[:, None, None].expand(-1, n_samples, 1)).squeeze(-1)  # [B, S]
    log_mean_prob = torch.logsumexp(y_lp, dim=1) - math.log(float(n_samples))
    return -log_mean_prob.mean()


def train_scale_head(
    base_model: MCCAResNet,
    x_train: np.ndarray,
    y_train: np.ndarray,
    dist: str = "gaussian",
    n_aleatoric: int = 16,
    epochs: int = 15,
    batch_size: int = 32,
    lr: float = 5e-4,
    joint_lr: float = 1e-5,
    weight_decay: float = 1e-4,
    seed: int = 0,
    device: str | torch.device | None = None,
) -> CategoricalScaleHead:
    """Attach CategoricalScaleHead on trained MCCAResNet and optimize MC-softmax NLL."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device) if device is not None else next(base_model.parameters()).device
    scale_head = CategoricalScaleHead(192, 5).to(dev)

    # Jointly train ScaleHead (lr=5e-4) + light fine-tune of stage3 & fc (lr=1e-5) so mu_W & logvar co-adapt
    for p in base_model.backbone.parameters():
        p.requires_grad = False
    for mod in (base_model.backbone.stage3, base_model.backbone.fc):
        for p in mod.parameters():
            p.requires_grad = True

    opt = torch.optim.AdamW(
        [
            {"params": scale_head.parameters(), "lr": lr},
            {"params": list(base_model.backbone.stage3.parameters()) + list(base_model.backbone.fc.parameters()), "lr": joint_lr},
        ],
        weight_decay=weight_decay,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    ds = TensorDataset(torch.from_numpy(np.asarray(x_train, dtype=np.float32)), torch.from_numpy(np.asarray(y_train, dtype=np.int64)))
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=gen)

    for _ in range(epochs):
        base_model.train()
        base_model.backbone.stem.eval()
        base_model.backbone.stage1.eval()
        base_model.backbone.stage2.eval()
        scale_head.train()
        for xb, yb in loader:
            xb = xb.to(dev, non_blocking=True)
            yb = yb.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            fmap = base_model.forward_feature_map(xb)
            mu_w = base_model.forward_logits_from_map(fmap)
            eta = scale_head(fmap)
            loss = mc_softmax_nll(mu_w, eta, yb, n_samples=n_aleatoric, dist=dist)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(scale_head.parameters()) + list(base_model.backbone.stage3.parameters()) + list(base_model.backbone.fc.parameters()), 5.0)
            opt.step()
        sched.step()

    base_model.eval()
    scale_head.eval()
    return scale_head


@torch.no_grad()
def nested_mc_predict(
    base_model: MCCAResNet,
    scale_head: CategoricalScaleHead,
    x: np.ndarray,
    m_samples: int = 30,
    s_samples: int = 16,
    dist: str = "gaussian",
    batch_size: int = 128,
    seed: int = 0,
    device: str | torch.device | None = None,
) -> dict[str, np.ndarray]:
    """Run nested M epistemic x S aleatoric forward passes.

    Returns [M, N, 5] outer probabilities plus decomposed U_epi_W and U_alea_W.
    """
    dev = torch.device(device) if device is not None else next(base_model.parameters()).device
    base_model.eval()
    scale_head.eval()
    enable_mc_dropout(base_model)
    torch.manual_seed(seed)

    xt = torch.from_numpy(np.asarray(x, dtype=np.float32))
    n = len(xt)
    probs_m = np.zeros((m_samples, n, 5), dtype=np.float64)
    v_alea_acc = np.zeros(n, dtype=np.float64)
    mean_sigma = np.zeros(n, dtype=np.float64)

    for m in range(m_samples):
        for i0 in range(0, n, batch_size):
            xb = xt[i0 : i0 + batch_size].to(dev)
            fmap = base_model.forward_feature_map(xb)
            mu_w = base_model.forward_logits_from_map(fmap).float()
            eta = scale_head(fmap).float()
            z = sample_latent_logits(mu_w, eta, n_samples=s_samples, dist=dist)  # [B, S, 5]
            pi_ms = F.softmax(z, dim=-1)                                          # [B, S, 5]
            p_m = pi_ms.mean(dim=1).cpu().numpy().astype(np.float64)            # [B, 5]
            p_m = np.clip(p_m, 1e-12, 1.0)
            p_m /= p_m.sum(axis=1, keepdims=True)
            probs_m[m, i0 : i0 + batch_size] = p_m

            # Within-mask variance trace = aleatoric spread on simplex
            v_within = torch.var(pi_ms, dim=1, unbiased=False).sum(dim=-1).cpu().numpy()
            v_alea_acc[i0 : i0 + batch_size] += v_within / float(m_samples)
            sig = torch.exp(0.5 * eta) if dist == "gaussian" else (math.sqrt(2.0) * torch.exp(eta))
            mean_sigma[i0 : i0 + batch_size] += sig.mean(dim=-1).cpu().numpy() / float(m_samples)

    disable_mc_dropout(base_model)

    p_mean = np.clip(probs_m.mean(axis=0), 1e-12, 1.0)
    p_mean /= p_mean.sum(axis=1, keepdims=True)
    h_total = entropy_from_probs(p_mean)
    h_cond = np.mean([entropy_from_probs(probs_m[m]) for m in range(m_samples)], axis=0)
    u_epi_w = np.clip(h_total - h_cond, 0.0, None)
    v_epi_w = np.sum(np.var(probs_m, axis=0), axis=1)

    return {
        "p_samples": probs_m,        # [M, N, 5]
        "p_mean": p_mean,            # [N, 5]
        "h_total": h_total,          # [N]
        "u_epi_w": u_epi_w,          # [N] BALD MI
        "u_alea_w": v_alea_acc,      # [N] within-mask simplex aleatoric variance
        "sigma_w_mean": mean_sigma,  # [N] mean latent std
        "v_epi_w": v_epi_w,          # [N] between-mask simplex variance
    }
