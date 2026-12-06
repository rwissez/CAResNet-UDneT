"""门控迭代精修器：把一段记录的窗口序列当作序列，迭代修正每个窗口的 logits。

动机
----
DPA-TISR（Nat. Biotechnol. 2026）的核心结构是"循环传播 + 门控单元"：
相邻帧的特征沿时间双向传播，用门控决定保留多少邻域信息。风电诊断里没有帧，
但**一条记录切出的窗口本身就是有序序列**，且相邻窗口重叠、共享同一段振动。
因此可以用一个轻量 GRU 在窗口序列上做"门控迭代"，把不确定窗口的预测
向确定窗口修正。

与推理期手工平滑的区别
----------------------
* 手工平滑：``p_i' = (1-α_i)p_i + α_i·mean(p_{i±1})``，规则固定、无参数；
* 本模块：门控权重由数据学习，且允许**多轮迭代**（GRU 沿时间 recurrent），
  还能利用"整段记录的故障是同一类"这一先验。

输入特征（逐窗口）
------------------
``[logits(C), entropy, msp, margin]`` —— 只用基模型的输出，不重新看波形，
因此这是一个**与基模型解耦的后处理模块**，可以复用到任意 backbone。

注意
----
* 训练/验证按**文件**划分，绝不按窗口随机划分；
* 精修器只在训练集上拟合，温度与阈值仍在校准集上拟合，测试集只做评估。
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from windgear.uncertainty.scores import (
    entropy_from_probs, margin_from_probs, msp_from_probs, softmax_np,
)

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# 数据组织
# --------------------------------------------------------------------------- #
def build_sequences(logits: np.ndarray, y: np.ndarray, files: Sequence[str]
                    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """按文件把窗口 logits 组成 [F, L, C] 序列（文件内保持原始顺序）。"""
    groups: Dict[str, List[int]] = {}
    for i, f in enumerate(np.asarray(files)):
        groups.setdefault(str(f), []).append(i)
    names = list(groups.keys())
    lengths = {len(v) for v in groups.values()}
    if len(lengths) != 1:
        raise ValueError(f"各文件窗口数不一致: {sorted(lengths)[:5]} ...")
    L = lengths.pop()
    seq = np.stack([logits[groups[n]] for n in names], axis=0)     # [F, L, C]
    lab = np.stack([y[groups[n]] for n in names], axis=0)          # [F, L]
    return seq.astype(np.float32), lab.astype(np.int64), names


def features_from_logits(logits: np.ndarray) -> np.ndarray:
    """logits（任意前导维度 + [C]）-> 同形状特征（logits + 熵 + MSP + margin）。"""
    shape = logits.shape
    z = np.asarray(logits, dtype=np.float64).reshape(-1, shape[-1])
    p = softmax_np(z, 1.0)
    ent = entropy_from_probs(p)[:, None]
    msp = msp_from_probs(p)[:, None]
    mar = margin_from_probs(p)[:, None]
    feat = np.concatenate([z, ent, msp, mar], axis=1).astype(np.float32)
    return feat.reshape(*shape[:-1], feat.shape[-1])


# --------------------------------------------------------------------------- #
# 模型
# --------------------------------------------------------------------------- #
class GatedRefiner(nn.Module):
    """双向 GRU + 残差：输出 = 原 logits + Δlogits。"""

    def __init__(self, in_dim: int, n_classes: int, hidden: int = 32,
                 n_layers: int = 1, dropout: float = 0.0,
                 residual: bool = True) -> None:
        super().__init__()
        self.n_classes = n_classes
        self.residual = residual
        self.gru = nn.GRU(in_dim, hidden, num_layers=n_layers, batch_first=True,
                          bidirectional=True,
                          dropout=dropout if n_layers > 1 else 0.0)
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden, n_classes),
        )
        # 零初始化残差头 + tanh 限幅：训练起点等价于"不精修"，
        # 且每次最多把 logits 挪动 ±1，避免把高置信预测直接推过决策边界。
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x: torch.Tensor, logits: torch.Tensor | None = None
                ) -> torch.Tensor:
        """x 为标准化特征；logits 为原始 logits（用于计算门控与残差基准）。

        门控 g = H(p)/ln(C)：基模型越不确定，修正量越大；越确定越保持原判。
        这对应 UDNet 的 ``(1-U)·原值 + U·新值``，只是把 U 换成熵。
        """
        h, _ = self.gru(x)
        delta = torch.tanh(self.head(h))
        base = x[..., : self.n_classes] if logits is None else logits
        if logits is not None:
            p = torch.softmax(logits, dim=-1)
            ent = -(p * (p + 1e-8).log()).sum(-1, keepdim=True)
            g = ent / math.log(self.n_classes)
            delta = delta * g
        return base + delta if self.residual else delta


# --------------------------------------------------------------------------- #
# 训练与推理
# --------------------------------------------------------------------------- #
@dataclass
class RefinerResult:
    model: GatedRefiner
    history: List[dict]
    best_val_acc: float
    best_epoch: int
    feat_mean: np.ndarray
    feat_std: np.ndarray


def _standardize(feat: np.ndarray, mean=None, std=None):
    if mean is None:
        mean = feat.reshape(-1, feat.shape[-1]).mean(axis=0)
        std = feat.reshape(-1, feat.shape[-1]).std(axis=0) + 1e-6
    return (feat - mean) / std, mean, std


def train_refiner(feat_train: np.ndarray, y_train: np.ndarray,
                  feat_val: np.ndarray, y_val: np.ndarray,
                  n_classes: int, epochs: int = 60, lr: float = 1e-3,
                  weight_decay: float = 1e-3, batch_files: int = 16,
                  patience: int = 10, seed: int = 0, device: str = "cpu",
                  hidden: int = 32) -> RefinerResult:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device(device)

    raw_train = feat_train[..., :n_classes].copy()
    raw_val = feat_val[..., :n_classes].copy()
    feat_train, mean, std = _standardize(feat_train)
    feat_val, _, _ = _standardize(feat_val, mean, std)
    xt = torch.as_tensor(feat_train, device=dev)
    yt = torch.as_tensor(y_train, device=dev)
    lt = torch.as_tensor(raw_train, device=dev)
    xv = torch.as_tensor(feat_val, device=dev)
    yv = torch.as_tensor(y_val, device=dev)
    lv = torch.as_tensor(raw_val, device=dev)

    model = GatedRefiner(feat_train.shape[-1], n_classes, hidden=hidden).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_loss, best_acc, best_state, best_epoch, bad = 1e9, -1.0, None, 0, 0
    history = []
    n_files = len(xt)
    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(n_files)
        losses = []
        for i in range(0, n_files, batch_files):
            idx = torch.as_tensor(perm[i:i + batch_files], device=dev)
            logits = model(xt[idx], lt[idx])
            loss = F.cross_entropy(logits.reshape(-1, n_classes), yt[idx].reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.append(float(loss.detach()))
        sched.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(xv, lv)
            vloss = float(F.cross_entropy(val_logits.reshape(-1, n_classes),
                                          yv.reshape(-1)))
            acc = float((val_logits.argmax(-1) == yv).float().mean())
        history.append({"epoch": ep, "loss": float(np.mean(losses)),
                        "val_loss": vloss, "val_acc": acc})
        # 以验证损失为准（准确率在训练集上很快饱和到 1.0，无法区分好坏）
        if vloss < best_loss - 1e-4:
            best_loss, best_acc, best_epoch, bad = vloss, acc, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return RefinerResult(model, history, best_acc, best_epoch, mean, std)


@torch.no_grad()
def refine(model: GatedRefiner, feat: np.ndarray, mean: np.ndarray,
           std: np.ndarray, device: str = "cpu") -> np.ndarray:
    """[F, L, C+3] 特征 -> [F, L, C] 精修后 logits。"""
    x = (feat - mean) / std
    dev = torch.device(device)
    out = model(torch.as_tensor(x, dtype=torch.float32, device=dev),
                torch.as_tensor(feat[..., :model.n_classes], dtype=torch.float32,
                                device=dev))
    return out.cpu().numpy()
