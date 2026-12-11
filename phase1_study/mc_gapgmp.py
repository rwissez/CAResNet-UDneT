"""Track B2a: Head-only MC Dropout inference on frozen GAP+GMP + CAResNet checkpoints."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]


def _load_heads027():
    spec = importlib.util.spec_from_file_location("heads027_p1", ROOT / "027/waveform_heads.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


HEADS027 = _load_heads027()


def _iter_signal_batches(sig_bank: dict[str, np.ndarray], df: pd.DataFrame, batch_size: int = 512):
    sp = df["sig0_path"].to_numpy()
    ws = df["window_start"].to_numpy(dtype=np.int64)
    n = len(ws)
    for i0 in range(0, n, batch_size):
        b = min(batch_size, n - i0)
        x_np = np.empty((b, 4096), dtype=np.float32)
        for j in range(b):
            st = int(ws[i0 + j])
            x_np[j] = sig_bank[sp[i0 + j]][st : st + 4096]
        mean = x_np.mean(axis=1, keepdims=True)
        std = x_np.std(axis=1, keepdims=True) + 1e-8
        x_np = (x_np - mean) / std
        yield torch.from_numpy(x_np[:, None, :])


@torch.no_grad()
def extract_pooled_gapgmp_from_ckpt(
    backbone_ckpt: Path,
    sig_bank: dict[str, np.ndarray],
    df: pd.DataFrame,
    device: torch.device,
    from_state_dict_key: str | None = None,
) -> torch.Tensor:
    """Run frozen CAResNet strictly in eval() and extract [N, 384] concatenated GAP+GMP vectors."""
    from windgear.models import build_model

    backbone = build_model("caresnet", in_channels=1, num_classes=5, length=4096).to(device)
    obj = torch.load(backbone_ckpt, map_location=device, weights_only=False)
    sd = obj[from_state_dict_key] if (from_state_dict_key and isinstance(obj, dict)) else (obj["state_dict"] if isinstance(obj, dict) and "state_dict" in obj else obj)
    backbone.load_state_dict(sd, strict=True)
    backbone.eval()

    pools = []
    use_amp = device.type == "cuda"
    for xb in _iter_signal_batches(sig_bank, df, batch_size=512):
        xb = xb.to(device)
        with torch.amp.autocast("cuda", enabled=use_amp):
            fmap = backbone.forward_feature_map(xb)
            pool = torch.cat([fmap.mean(-1), fmap.amax(-1)], dim=1)
        pools.append(pool.float().cpu())
    return torch.cat(pools, dim=0)


def load_gapgmp_head(head_ckpt: Path, device: torch.device) -> nn.Module:
    head = HEADS027.GAPGMPHead().to(device)
    obj = torch.load(head_ckpt, map_location=device, weights_only=False)
    sd = obj["head"] if isinstance(obj, dict) and "head" in obj else obj
    head.load_state_dict(sd, strict=True)
    head.eval()
    return head


def enable_head_dropout_only(head: nn.Module) -> list[nn.Dropout]:
    """Keep LayerNorm strictly in eval() and activate ONLY Dropout modules."""
    head.eval()
    drops: list[nn.Dropout] = []
    for mod in head.modules():
        if isinstance(mod, nn.Dropout):
            mod.train()
            drops.append(mod)
    if not drops:
        raise RuntimeError("No nn.Dropout found inside GAPGMPHead")
    return drops


@torch.no_grad()
def predict_gapgmp_det_and_mc(
    head: nn.Module,
    pooled: torch.Tensor,
    device: torch.device,
    m_samples: int = 30,
    seed: int = 0,
    eps: float = 1e-12,
) -> dict[str, np.ndarray]:
    """Evaluate GAPGMPHead both deterministically and with M head-only MC Dropout passes."""
    head.to(device).eval()
    n = len(pooled)
    logits_det = np.concatenate([head.classifier(x.to(device)).float().cpu().numpy() for x in pooled.split(2048)], axis=0)
    z_det = logits_det - logits_det.max(axis=1, keepdims=True)
    q_det = np.exp(z_det) / np.exp(z_det).sum(axis=1, keepdims=True)
    q_det = np.clip(q_det, eps, 1.0)
    q_det /= q_det.sum(axis=1, keepdims=True)

    enable_head_dropout_only(head)
    # Audit invariant: LayerNorm stays eval, Dropout is train
    assert not head.classifier[0].training, "LayerNorm must stay in eval() mode!"
    assert head.classifier[1].training, "Dropout must be active during MC passes!"

    torch.manual_seed(seed)
    logits_m = np.zeros((m_samples, n, 2), dtype=np.float64)
    q_m = np.zeros((m_samples, n, 2), dtype=np.float64)

    p_dev = pooled.to(device)
    for m in range(m_samples):
        lm = head.classifier(p_dev).float().cpu().numpy().astype(np.float64)
        logits_m[m] = lm
        zm = lm - lm.max(axis=1, keepdims=True)
        qm = np.exp(zm) / np.exp(zm).sum(axis=1, keepdims=True)
        qm = np.clip(qm, eps, 1.0)
        qm /= qm.sum(axis=1, keepdims=True)
        q_m[m] = qm

    head.eval()
    q_mean = np.clip(q_m.mean(axis=0), eps, 1.0)
    q_mean /= q_mean.sum(axis=1, keepdims=True)

    h_tot = -(q_mean * np.log(q_mean)).sum(axis=1)
    h_cond = -np.mean((q_m * np.log(q_m)).sum(axis=2), axis=0)
    u_epi_mi = np.clip(h_tot - h_cond, 0.0, None)

    # Logit-space difference z_1 - z_0 std across MC draws (unbounded binary logit spread)
    dz_m = logits_m[:, :, 1] - logits_m[:, :, 0]
    sigma_z_g2 = np.std(dz_m, axis=0)

    return {
        "q_det": q_det,            # [N, 2]
        "q_samples": q_m,          # [M, N, 2]
        "q_mean": q_mean,          # [N, 2]
        "h_tot_g2": h_tot,         # [N]
        "u_epi_g2": u_epi_mi,      # [N]
        "sigma_z_g2": sigma_z_g2,  # [N]
        "dz_det": logits_det[:, 1] - logits_det[:, 0],
    }
