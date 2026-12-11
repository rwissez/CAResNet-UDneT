"""Branch 025 MC Dropout CAResNet wrapper and partial/full fine-tuning trainer."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from windgear.models.caresnet import CAResNet  # noqa: E402
from windgear.uncertainty.epistemic import disable_mc_dropout, enable_mc_dropout  # noqa: E402
from windgear.uncertainty.scores import entropy_from_probs  # noqa: E402


class MCCAResNet(nn.Module):
    """4096-pt CAResNet with structured spatial/feature Dropout for MC epistemic inference."""

    def __init__(
        self,
        p_s2: float = 0.10,
        p_s3: float = 0.15,
        p_fc: float = 0.20,
        in_channels: int = 1,
        num_classes: int = 5,
        length: int = 4096,
    ) -> None:
        super().__init__()
        self.backbone = CAResNet(
            in_channels=in_channels,
            num_classes=num_classes,
            dropout=0.0,
            width_mult=1.0,
            head="flatten",
            use_eca=True,
            length=length,
        )
        self.drop_s2 = nn.Dropout1d(p_s2) if p_s2 > 0 else nn.Identity()
        self.drop_s3a = nn.Dropout1d(p_s3) if p_s3 > 0 else nn.Identity()
        self.drop_s3b = nn.Dropout1d(p_s3) if p_s3 > 0 else nn.Identity()
        self.drop_fc = nn.Dropout(p_fc) if p_fc > 0 else nn.Identity()

    def load_015_checkpoint(self, ckpt_path: Path | str, strict: bool = True) -> None:
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        self.backbone.load_state_dict(sd, strict=strict)

    def configure_trainable(self, mode: str = "partial") -> list[nn.Parameter]:
        """Configure trainable layers: 'partial' (stage3 + fc) or 'full'."""
        for p in self.backbone.parameters():
            p.requires_grad = False
        if mode == "partial":
            for mod in (self.backbone.stage3, self.backbone.fc):
                for p in mod.parameters():
                    p.requires_grad = True
        elif mode == "full":
            for p in self.backbone.parameters():
                p.requires_grad = True
        elif mode == "frozen":
            pass
        else:
            raise ValueError(f"Unknown trainable mode: {mode}")
        return [p for p in self.parameters() if p.requires_grad]

    def forward_feature_map(self, x: torch.Tensor) -> torch.Tensor:
        h = self.backbone.stem(x)
        h = self.backbone.stage1(h)
        h = self.drop_s2(self.backbone.stage2(h))
        # stage3 children: ConvBlock(0), ConvBlock(1), ResECABlock(2), ResECABlock(3)
        h = self.backbone.stage3[0](h)
        h = self.backbone.stage3[1](h)
        h = self.drop_s3a(self.backbone.stage3[2](h))
        h = self.drop_s3b(self.backbone.stage3[3](h))
        return h  # [B, 192, 64]

    def forward_logits_from_map(self, feat_map: torch.Tensor) -> torch.Tensor:
        flat = self.drop_fc(feat_map.flatten(1))
        return self.backbone.fc(flat)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fmap = self.forward_feature_map(x)
        return self.forward_logits_from_map(fmap)


def train_mc_caresnet(
    x_train: np.ndarray,
    y_train: np.ndarray,
    init_ckpt: Path | None = None,
    mode: str = "partial",
    p_s2: float = 0.10,
    p_s3: float = 0.15,
    p_fc: float = 0.20,
    epochs: int = 15,
    batch_size: int = 32,
    lr: float = 5e-5,
    weight_decay: float = 1e-4,
    seed: int = 0,
    device: str | torch.device = "cuda" if torch.cuda.is_available() else "cpu",
) -> MCCAResNet:
    """Train or fine-tune MCCAResNet strictly on a given source training split."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)
    model = MCCAResNet(p_s2=p_s2, p_s3=p_s3, p_fc=p_fc).to(dev)
    if init_ckpt is not None:
        model.load_015_checkpoint(init_ckpt, strict=True)
    params = model.configure_trainable(mode=mode)
    if not params:
        model.eval()
        return model

    ds = TensorDataset(torch.from_numpy(np.asarray(x_train, dtype=np.float32)), torch.from_numpy(np.asarray(y_train, dtype=np.int64)))
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=gen, drop_last=False)

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    for _ in range(epochs):
        model.train()
        if mode == "partial":
            # Keep frozen stem/stage1/stage2 in eval mode deterministically
            model.backbone.stem.eval()
            model.backbone.stage1.eval()
            model.backbone.stage2.eval()
        for xb, yb in loader:
            xb = xb.to(dev, non_blocking=True)
            yb = yb.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(xb)
                loss = F.cross_entropy(logits, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            scaler.step(opt)
            scaler.update()
        sched.step()

    model.eval()
    return model


@torch.no_grad()
def mc_predict(
    model: MCCAResNet,
    x: np.ndarray,
    n_samples: int = 30,
    batch_size: int = 128,
    seed: int = 0,
    device: str | torch.device | None = None,
) -> dict[str, np.ndarray]:
    """Run M stochastic MC Dropout passes (keeping ChannelNorm/LayerNorm in eval mode)."""
    dev = torch.device(device) if device is not None else next(model.parameters()).device
    model.eval()
    enable_mc_dropout(model)
    torch.manual_seed(seed)

    xt = torch.from_numpy(np.asarray(x, dtype=np.float32))
    n = len(xt)
    probs_m = np.zeros((n_samples, n, 5), dtype=np.float64)

    for m in range(n_samples):
        for i0 in range(0, n, batch_size):
            xb = xt[i0 : i0 + batch_size].to(dev)
            logits = model(xb).float()
            probs = F.softmax(logits, dim=-1).cpu().numpy().astype(np.float64)
            probs = np.clip(probs, 1e-12, 1.0)
            probs /= probs.sum(axis=1, keepdims=True)
            probs_m[m, i0 : i0 + batch_size] = probs

    disable_mc_dropout(model)

    p_mean = np.clip(probs_m.mean(axis=0), 1e-12, 1.0)
    p_mean /= p_mean.sum(axis=1, keepdims=True)
    h_total = entropy_from_probs(p_mean)
    h_alea_w = np.mean([entropy_from_probs(probs_m[m]) for m in range(n_samples)], axis=0)
    u_epi_w = np.clip(h_total - h_alea_w, 0.0, None)
    v_epi_w = np.sum(np.var(probs_m, axis=0), axis=1)

    return {
        "p_samples": probs_m,       # [M, N, 5]
        "p_mean": p_mean,           # [N, 5]
        "h_total": h_total,         # [N]
        "u_epi_w": u_epi_w,         # [N] BALD MI
        "u_alea_mc": h_alea_w,      # [N] expected single-pass entropy
        "v_epi_w": v_epi_w,         # [N] probability variance trace
    }
