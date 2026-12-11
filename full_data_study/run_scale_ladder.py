"""Canonical data-scale ladder across K in {300, 1000, 2000, 4000, all_valid}.

Models evaluated identically at each scale K:
  1. W_det        : Deterministic CAResNet (4-speed source OOF + full source)
  2. 024_E2b      : Factorized hierarchical posterior (W_det + P_5 + WB nested OOF + calib T_post)
  3. 025_A1       : Partial fine-tuned MCCAResNet (stage3 + fc, MC Dropout M=30) + P_Laplace + WB_Laplace -> det/MC
  4. 025_C1       : Full joint hierarchical MC propagation (025-A1 M=30 + PhysicsLaplace M=30, S=16 + calib T_post)
  5. 027_GAPGMP_D2: Frozen scale-matched CAResNet backbone + GAPGMPHead + D2 2-stage physics + soft fusion + calib T_post

Zero target test/OOD leakage: early stopping on full source model uses last 10% tail of each source training file;
temperature & record-level thresholds use only calib.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
THIS_DIR = Path(__file__).resolve().parent
for p in (str(ROOT), str(THIS_DIR), str(ROOT / "024"), str(ROOT / "025"), str(ROOT / "027")):
    if p not in sys.path:
        sys.path.insert(0, p)

from hierarchical_propagation import propagate_joint_hierarchical  # noqa: E402
from mc_caresnet import MCCAResNet  # noqa: E402
from metrics_suite import classification_metrics, record_decision_metrics, trustworthiness_metrics  # noqa: E402
from physics_laplace import PhysicsLaplaceModel  # noqa: E402
from routing_factorized import TOOTH_FAULTS, apply_temperature, factorized_posterior, fit_post_temperature  # noqa: E402
from windgear.models import build_model  # noqa: E402
from windgear.uncertainty.epistemic import disable_mc_dropout, enable_mc_dropout  # noqa: E402
from windgear.uncertainty.scores import entropy_from_probs  # noqa: E402


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


T021 = _load_mod("t021_sl", ROOT / "021/train.py")
NW024 = _load_mod("nw024_sl", ROOT / "024/nested_wear.py")
HEADS027 = _load_mod("heads027_sl", ROOT / "027/waveform_heads.py")
PHYS027 = _load_mod("phys027_sl", ROOT / "027/physics_specialized.py")
FUS027 = _load_mod("fus027_sl", ROOT / "027/hierarchical_fusion.py")
PCOLS = list(T021.PCOLS)


def load_signal_bank(cache_dir: Path, meta_df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Memory-map raw float32 ch0 signals per recording (~0.1 GB active RAM instead of 2.4 GB)."""
    bank = {}
    for rel in meta_df["sig0_path"].unique():
        bank[rel] = np.load(ROOT / rel, mmap_mode="r")
    return bank


def iter_window_batches(
    sig_bank: dict[str, np.ndarray],
    sig_paths: np.ndarray,
    win_starts: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
    shuffle: bool = False,
    rng: np.random.Generator | None = None,
    length: int = 4096,
):
    """Yield vectorized [B, 1, 4096] per-window-std normalized tensors and int64 labels."""
    n = len(win_starts)
    order = rng.permutation(n) if (shuffle and rng is not None) else np.arange(n)
    offsets = np.arange(length, dtype=np.int64)[None, :]
    for i0 in range(0, n, batch_size):
        idx = order[i0 : i0 + batch_size]
        b = len(idx)
        x_np = np.empty((b, length), dtype=np.float32)
        sp_b = sig_paths[idx]
        st_b = win_starts[idx]
        for j in range(b):
            s = sig_bank[sp_b[j]]
            st = int(st_b[j])
            x_np[j] = s[st : st + length]
        mean = x_np.mean(axis=1, keepdims=True)
        std = x_np.std(axis=1, keepdims=True) + 1e-8
        x_np = (x_np - mean) / std
        yield torch.from_numpy(x_np[:, None, :]), torch.from_numpy(labels[idx].astype(np.int64))


@torch.no_grad()
def predict_model_probs(
    model: nn.Module,
    sig_bank: dict[str, np.ndarray],
    df: pd.DataFrame,
    device: torch.device,
    batch_size: int = 512,
) -> tuple[np.ndarray, torch.Tensor]:
    """Return [N, 5] softmax probs and [N, 384] pooled (GAP+GMP) feature vectors."""
    model.eval()
    sp = df["sig0_path"].to_numpy()
    ws = df["window_start"].to_numpy(dtype=np.int64)
    yy = df["y_true"].to_numpy(dtype=np.int64)
    probs_list, pool_list = [], []
    use_amp = device.type == "cuda"
    for xb, _ in iter_window_batches(sig_bank, sp, ws, yy, batch_size=batch_size, shuffle=False):
        xb = xb.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            fmap = model.forward_feature_map(xb)
            logits = model.fc(fmap.flatten(1))
            pooled = torch.cat([fmap.mean(-1), fmap.amax(-1)], dim=1)
        pr = F.softmax(logits.float(), dim=-1).cpu().numpy().astype(np.float64)
        pr = np.clip(pr, 1e-12, 1.0)
        pr /= pr.sum(axis=1, keepdims=True)
        probs_list.append(pr)
        pool_list.append(pooled.float().cpu())
    return np.concatenate(probs_list, axis=0), torch.cat(pool_list, dim=0)


def _train_eval_loss(
    model: nn.Module,
    sig_bank: dict[str, np.ndarray],
    df: pd.DataFrame,
    device: torch.device,
    batch_size: int = 256,
) -> tuple[float, float]:
    model.eval()
    sp = df["sig0_path"].to_numpy()
    ws = df["window_start"].to_numpy(dtype=np.int64)
    yy = df["y_true"].to_numpy(dtype=np.int64)
    tot_loss, tot_ok, tot_n = 0.0, 0, 0
    use_amp = device.type == "cuda"
    with torch.no_grad():
        for xb, yb in iter_window_batches(sig_bank, sp, ws, yy, batch_size=batch_size, shuffle=False):
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(xb)
                loss = F.cross_entropy(logits, yb, reduction="sum")
            tot_loss += float(loss.item())
            tot_ok += int((logits.argmax(1) == yb).sum().item())
            tot_n += int(len(yb))
    return tot_loss / max(tot_n, 1), tot_ok / max(tot_n, 1)


def _source_tail_val_mask(df: pd.DataFrame, val_frac: float = 0.10) -> np.ndarray:
    """Strictly contiguous tail validation inside training files (zero test/calib peeking)."""
    is_val = np.zeros(len(df), dtype=bool)
    for f, g in df.groupby("file", sort=False):
        idx = g.index.to_numpy()
        n_val = max(1, int(round(len(idx) * val_frac)))
        is_val[idx[-n_val:]] = True
    return is_val


def train_det_caresnet(
    sig_bank: dict[str, np.ndarray],
    df_train: pd.DataFrame,
    df_val: pd.DataFrame | None,
    epochs: int,
    patience: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: torch.device,
) -> tuple[nn.Module, list[dict], int]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_model("caresnet", in_channels=1, num_classes=5, length=4096).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    sp = df_train["sig0_path"].to_numpy()
    ws = df_train["window_start"].to_numpy(dtype=np.int64)
    yy = df_train["y_true"].to_numpy(dtype=np.int64)

    best_loss = float("inf")
    best_sd = None
    no_imp = 0
    steps = 0
    curves = []
    for ep in range(1, epochs + 1):
        model.train()
        ep_loss, ep_n = 0.0, 0
        for xb, yb in iter_window_batches(sig_bank, sp, ws, yy, batch_size=batch_size, shuffle=True, rng=rng):
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(xb)
                loss = F.cross_entropy(logits, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            ep_loss += float(loss.detach().item()) * len(yb)
            ep_n += len(yb)
            steps += 1
        sched.step()
        tr_loss = ep_loss / max(ep_n, 1)
        val_loss, val_acc = _train_eval_loss(model, sig_bank, df_val, device) if df_val is not None else (tr_loss, float("nan"))
        curves.append({"epoch": ep, "train_loss": round(tr_loss, 5), "val_loss": round(val_loss, 5), "val_acc": round(val_acc, 4)})
        if val_loss < best_loss - 1e-4:
            best_loss = val_loss
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if ep >= 8 and no_imp >= patience:
                break
    if best_sd is not None:
        model.load_state_dict(best_sd)
    model.eval()
    return model, curves, steps


def train_mc_a1_from_det(
    sig_bank: dict[str, np.ndarray],
    df_train: pd.DataFrame,
    det_sd: dict,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: torch.device,
) -> tuple[MCCAResNet, int]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = MCCAResNet(0.10, 0.15, 0.20).to(device)
    model.backbone.load_state_dict(det_sd, strict=True)
    params = model.configure_trainable(mode="partial")
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    sp = df_train["sig0_path"].to_numpy()
    ws = df_train["window_start"].to_numpy(dtype=np.int64)
    yy = df_train["y_true"].to_numpy(dtype=np.int64)
    steps = 0
    for _ in range(epochs):
        model.train()
        model.backbone.stem.eval()
        model.backbone.stage1.eval()
        model.backbone.stage2.eval()
        for xb, yb in iter_window_batches(sig_bank, sp, ws, yy, batch_size=batch_size, shuffle=True, rng=rng):
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = F.cross_entropy(model(xb), yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            scaler.step(opt)
            scaler.update()
            steps += 1
        sched.step()
    model.eval()
    return model, steps


def _mc_forward_from_s2(model: MCCAResNet, h_s2: torch.Tensor) -> torch.Tensor:
    h = model.drop_s2(h_s2)
    h = model.backbone.stage3[0](h)
    h = model.backbone.stage3[1](h)
    h = model.drop_s3a(model.backbone.stage3[2](h))
    h = model.drop_s3b(model.backbone.stage3[3](h))
    return model.forward_logits_from_map(h)


@torch.no_grad()
def mc_predict_df(
    model: MCCAResNet,
    sig_bank: dict[str, np.ndarray],
    df: pd.DataFrame,
    device: torch.device,
    n_mc: int = 30,
    batch_size: int = 512,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return det [N, 5], mc_samples [M, N, 5], and u_epi_w [N] reusing deterministic stage2 features."""
    sp = df["sig0_path"].to_numpy()
    ws = df["window_start"].to_numpy(dtype=np.int64)
    yy = df["y_true"].to_numpy(dtype=np.int64)
    use_amp = device.type == "cuda"

    n = len(df)
    p_det = np.zeros((n, 5), dtype=np.float64)
    probs_m = np.zeros((n_mc, n, 5), dtype=np.float64)
    torch.manual_seed(seed)

    off = 0
    for xb, _ in iter_window_batches(sig_bank, sp, ws, yy, batch_size=batch_size, shuffle=False):
        xb = xb.to(device, non_blocking=True)
        bsz = len(xb)
        model.eval()
        disable_mc_dropout(model)
        with torch.amp.autocast("cuda", enabled=use_amp):
            h_s2 = model.backbone.stage2(model.backbone.stage1(model.backbone.stem(xb)))
            pd_b = F.softmax(_mc_forward_from_s2(model, h_s2).float(), dim=-1).cpu().numpy().astype(np.float64)
        pd_b = np.clip(pd_b, 1e-12, 1.0)
        pd_b /= pd_b.sum(axis=1, keepdims=True)
        p_det[off : off + bsz] = pd_b

        enable_mc_dropout(model)
        draws_gpu = []
        for _ in range(n_mc):
            with torch.amp.autocast("cuda", enabled=use_amp):
                draws_gpu.append(F.softmax(_mc_forward_from_s2(model, h_s2).float(), dim=-1))
        draws_np = torch.stack(draws_gpu, dim=0).cpu().numpy().astype(np.float64)
        draws_np = np.clip(draws_np, 1e-12, 1.0)
        draws_np /= draws_np.sum(axis=2, keepdims=True)
        probs_m[:, off : off + bsz, :] = draws_np
        off += bsz
    disable_mc_dropout(model)

    p_mean = np.clip(probs_m.mean(axis=0), 1e-12, 1.0)
    p_mean /= p_mean.sum(axis=1, keepdims=True)
    h_tot = entropy_from_probs(p_mean)
    h_cond = np.mean([entropy_from_probs(probs_m[m]) for m in range(n_mc)], axis=0)
    u_epi = np.clip(h_tot - h_cond, 0.0, None)
    return p_det, probs_m, u_epi


def fit_gapgmp_head(pooled_features: torch.Tensor, labels: torch.Tensor, epochs: int, device: torch.device, seed: int) -> nn.Module:
    torch.manual_seed(seed)
    mask = (labels == 0) | (labels == 3)
    head = HEADS027.GAPGMPHead().to(device)
    ds = torch.utils.data.TensorDataset(pooled_features[mask], (labels[mask] == 3).long())
    loader = torch.utils.data.DataLoader(ds, batch_size=128, shuffle=True)
    opt = torch.optim.AdamW(head.parameters(), lr=5e-4, weight_decay=1e-2)
    head.train()
    for _ in range(epochs):
        for xf, yf in loader:
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(head.classifier(xf.to(device)), yf.to(device))
            loss.backward()
            opt.step()
    head.eval()
    return head


@torch.no_grad()
def score_gapgmp_head(head: nn.Module, pooled_features: torch.Tensor, device: torch.device) -> np.ndarray:
    head.eval()
    return np.concatenate([head.classifier(x.to(device)).softmax(1).cpu().numpy() for x in pooled_features.split(1024)], axis=0)


def run_scale(
    scale_name: str,
    meta_df: pd.DataFrame,
    phys_all: np.ndarray,
    scale_idx: dict[str, list[int]],
    sig_bank: dict[str, np.ndarray],
    out_dir: Path,
    device: torch.device,
    epochs_w: int = 25,
    epochs_a1: int = 12,
    epochs_h2: int = 30,
    seed: int = 0,
    overwrite: bool = False,
) -> dict:
    sdir = out_dir / f"scale_{scale_name}"
    if (sdir / "done.json").exists() and not overwrite:
        print(f"[scale={scale_name}] Already completed, loading cached done.json", flush=True)
        return json.loads((sdir / "done.json").read_text(encoding="utf-8"))

    t_scale = time.time()
    sdir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = sdir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Assemble DataFrames per split with PCOLS attached cleanly
    split_map = {"train": "source_oof", "calib": "calib", "test": "test", "test_ood": "test_ood"}
    frames = {}
    for raw_sp, sp in split_map.items():
        idxs = np.asarray(scale_idx[raw_sp], dtype=np.int64)
        df_sp = meta_df.iloc[idxs].reset_index(drop=True).copy()
        df_phys = pd.DataFrame(phys_all[idxs], columns=PCOLS)
        frames[sp] = pd.concat([df_sp, df_phys], axis=1)

    src = frames["source_oof"]
    y_map = {sp: frames[sp]["y_true"].to_numpy(dtype=int) for sp in frames}
    files_map = {sp: frames[sp]["file"].to_numpy() for sp in frames}
    spd_src = src["speed"].to_numpy(dtype=float)
    uniq_speeds = sorted(np.unique(spd_src).tolist())
    n_src = len(src)
    bs_w = 64 if scale_name == "300" else (128 if scale_name == "1000" else 256)

    # ------------------------------------------------------------------
    # 1) Deterministic CAResNet (4-speed OOF + full source) & Feature Maps
    # ------------------------------------------------------------------
    t0 = time.time()
    w_det = {"source_oof": np.zeros((n_src, 5), dtype=np.float64)}
    fmap_src_oof = torch.empty((n_src, 384), dtype=torch.float32)
    fold_det_sds = {}
    curves_log = []
    w_steps_total = 0

    for k, spd in enumerate(uniq_speeds):
        held = spd_src == spd
        df_tr_k = src.loc[~held].reset_index(drop=True)
        val_m = _source_tail_val_mask(df_tr_k, 0.10)
        m_k, crv_k, st_k = train_det_caresnet(
            sig_bank,
            df_tr_k.loc[~val_m].reset_index(drop=True),
            df_tr_k.loc[val_m].reset_index(drop=True),
            epochs=epochs_w, patience=6, batch_size=bs_w, lr=1e-4, seed=seed + k, device=device,
        )
        w_steps_total += st_k
        for c in crv_k:
            curves_log.append({"stage": f"W_fold{k}", **c})
        sd_k = {kk: vv.detach().cpu() for kk, vv in m_k.state_dict().items()}
        fold_det_sds[k] = sd_k
        torch.save(sd_k, ckpt_dir / f"W_fold{k}.pt")
        pr_k, fm_k = predict_model_probs(m_k, sig_bank, src.loc[held].reset_index(drop=True), device)
        w_det["source_oof"][held] = pr_k
        fmap_src_oof[held] = fm_k
        print(f"  [scale={scale_name}] W_fold{k} ({spd:.0f}Hz) done ({len(crv_k)} ep, elapsed={time.time()-t0:.1f}s)", flush=True)

    # Full source CAResNet (strictly source tail validation)
    val_full = _source_tail_val_mask(src, 0.10)
    m_full, crv_full, st_full = train_det_caresnet(
        sig_bank,
        src.loc[~val_full].reset_index(drop=True),
        src.loc[val_full].reset_index(drop=True),
        epochs=epochs_w, patience=6, batch_size=bs_w, lr=1e-4, seed=seed + 100, device=device,
    )
    w_steps_total += st_full
    for c in crv_full:
        curves_log.append({"stage": "W_full", **c})
    full_det_sd = {kk: vv.detach().cpu() for kk, vv in m_full.state_dict().items()}
    torch.save(full_det_sd, ckpt_dir / "W_full.pt")

    fmap_targets = {}
    for sp in ("calib", "test", "test_ood"):
        pr_sp, fm_sp = predict_model_probs(m_full, sig_bank, frames[sp], device)
        w_det[sp] = pr_sp
        fmap_targets[sp] = fm_sp

    # Also extract full-source backbone features on src train for 027 full head2 training
    _, fmap_src_full = predict_model_probs(m_full, sig_bank, src, device)
    pd.DataFrame(curves_log).to_csv(sdir / "training_curves_W.csv", index=False)
    t_w_sec = time.time() - t0
    print(f"[scale={scale_name}] W_det done in {t_w_sec:.1f}s (steps={w_steps_total})", flush=True)

    # Calibrate standalone W_det on calib
    tw = T021.temperature(w_det["calib"], y_map["calib"])
    probs_by_model: dict[str, dict[str, np.ndarray]] = {
        "W_CAResNet": {sp: T021.calibrate(w_det[sp], tw) for sp in frames}
    }

    # ------------------------------------------------------------------
    # 2) 024/E2b (P + nested/OOF WB + factorized posterior + T_post)
    # ------------------------------------------------------------------
    t0 = time.time()
    p_raw = {"source_oof": np.zeros((n_src, 5), dtype=np.float64)}
    for k, spd in enumerate(uniq_speeds):
        held = spd_src == spd
        mp = T021.fit_p(src.loc[~held])
        p_raw["source_oof"][held] = mp.predict_proba(T021.physics_x(src.loc[held]))
    full_p = T021.fit_p(src)
    for sp in ("calib", "test", "test_ood"):
        p_raw[sp] = full_p.predict_proba(T021.physics_x(frames[sp]))

    tp = T021.temperature(p_raw["calib"], y_map["calib"])
    src_e1 = src.copy()
    src_e1["p_pred"] = T021.calibrate(p_raw["source_oof"], tp).argmax(axis=1)
    src_e1["sample_id"] = src_e1["global_idx"].astype(str)
    src_e1["window_sha256"] = src_e1["global_idx"].astype(str)
    wb_full, wb_cols, _, oof_e1, _ = NW024.fit_deploy_wear_model(src_e1, gate_col="p_pred", base_col="p_pred")
    oof_wmap = dict(zip(oof_e1["sample_id"], oof_e1["wear_score"]))
    wear_scores = {"source_oof": np.array([oof_wmap[str(gid)] for gid in src["global_idx"]], dtype=np.float64)}
    for sp in ("calib", "test", "test_ood"):
        wear_scores[sp] = NW024.predict(wb_full, frames[sp], wb_cols)

    e2b_raw = {sp: factorized_posterior(w_det[sp], p_raw[sp], q_wear=wear_scores[sp]) for sp in frames}
    t_e2b = fit_post_temperature(e2b_raw["calib"], y_map["calib"])
    probs_by_model["024_E2b"] = {sp: apply_temperature(e2b_raw[sp], t_e2b) for sp in frames}
    t_e2b_sec = time.time() - t0

    # ------------------------------------------------------------------
    # 3) 025-A1 (det & MC) and 025-C1 (Joint Hierarchical Propagation)
    # ------------------------------------------------------------------
    t0 = time.time()
    n_mc, n_alea = 30, 16
    w_a1_det = {"source_oof": np.zeros((n_src, 5), dtype=np.float64)}
    w_a1_mc = {"source_oof": np.zeros((n_mc, n_src, 5), dtype=np.float64)}
    w_a1_uepi = {"source_oof": np.zeros(n_src, dtype=np.float64)}
    a1_steps_total = 0

    for k, spd in enumerate(uniq_speeds):
        held = spd_src == spd
        m_a1_k, st_a1 = train_mc_a1_from_det(
            sig_bank, src.loc[~held].reset_index(drop=True), fold_det_sds[k],
            epochs=epochs_a1, batch_size=bs_w, lr=5e-5, seed=seed + k, device=device,
        )
        a1_steps_total += st_a1
        torch.save(m_a1_k.state_dict(), ckpt_dir / f"A1_fold{k}.pt")
        p_d, p_m, ue = mc_predict_df(m_a1_k, sig_bank, src.loc[held].reset_index(drop=True), device, n_mc=n_mc, seed=seed + k)
        w_a1_det["source_oof"][held] = p_d
        w_a1_mc["source_oof"][:, held, :] = p_m
        w_a1_uepi["source_oof"][held] = ue

    m_a1_full, st_a1f = train_mc_a1_from_det(
        sig_bank, src.reset_index(drop=True), full_det_sd,
        epochs=epochs_a1, batch_size=bs_w, lr=5e-5, seed=seed + 100, device=device,
    )
    a1_steps_total += st_a1f
    torch.save(m_a1_full.state_dict(), ckpt_dir / "A1_full.pt")
    for sp in ("calib", "test", "test_ood"):
        p_d, p_m, ue = mc_predict_df(m_a1_full, sig_bank, frames[sp], device, n_mc=n_mc, seed=seed + 200)
        w_a1_det[sp] = p_d
        w_a1_mc[sp] = p_m
        w_a1_uepi[sp] = ue

    # Physics Laplace + IQR jitter
    phys_lap = {"source_oof": {"p_samples": np.zeros((n_mc, n_src, 5)), "q_wb_samples": np.zeros((n_mc, n_src)), "p_map": np.zeros((n_src, 5)), "q_wb_map": np.zeros(n_src), "u_alea_p": np.zeros(n_src)}}
    for k, spd in enumerate(uniq_speeds):
        held = spd_src == spd
        pl_k = PhysicsLaplaceModel(c_reg=0.1).fit(src.loc[~held])
        sm_k = pl_k.sample_posteriors(src.loc[held], m_samples=n_mc, s_jitter=n_alea, seed=seed + k)
        for key in ("p_samples", "q_wb_samples"):
            phys_lap["source_oof"][key][:, held] = sm_k[key]
        for key in ("p_map", "q_wb_map", "u_alea_p"):
            phys_lap["source_oof"][key][held] = sm_k[key]
    pl_full = PhysicsLaplaceModel(c_reg=0.1).fit(src)
    for sp in ("calib", "test", "test_ood"):
        phys_lap[sp] = pl_full.sample_posteriors(frames[sp], m_samples=n_mc, s_jitter=n_alea, seed=seed + 50)

    # 025_A1 standalone (MC mean calibrated) & 025_C1 (joint hierarchical propagation)
    w_a1_mean = {sp: (w_a1_mc[sp].mean(axis=0) / w_a1_mc[sp].mean(axis=0).sum(axis=1, keepdims=True)) for sp in frames}
    tw_a1 = T021.temperature(w_a1_mean["calib"], y_map["calib"])
    probs_by_model["025_A1_W"] = {sp: T021.calibrate(w_a1_mean[sp], tw_a1) for sp in frames}

    hier_prop = {
        sp: propagate_joint_hierarchical(
            w_a1_mc[sp], phys_lap[sp]["p_samples"], phys_lap[sp]["q_wb_samples"], u_alea_p=phys_lap[sp]["u_alea_p"]
        )
        for sp in frames
    }
    cal_c1_mean = np.clip(hier_prop["calib"]["p_hier_samples"].mean(axis=0), 1e-12, 1.0)
    cal_c1_mean /= cal_c1_mean.sum(axis=1, keepdims=True)
    t_c1 = fit_post_temperature(cal_c1_mean, y_map["calib"])
    probs_by_model["025_C1"] = {}
    u_epi_by_model = {"025_A1_W": w_a1_uepi, "025_C1": {sp: hier_prop[sp]["u_epi_hier"] for sp in frames}}
    for sp in frames:
        draws = np.stack([apply_temperature(hier_prop[sp]["p_hier_samples"][m], t_c1) for m in range(n_mc)], axis=0)
        pm = np.clip(draws.mean(axis=0), 1e-12, 1.0)
        pm /= pm.sum(axis=1, keepdims=True)
        probs_by_model["025_C1"][sp] = pm
    t_025_sec = time.time() - t0
    print(f"[scale={scale_name}] 025 done in {t_025_sec:.1f}s (steps={a1_steps_total})", flush=True)

    # ------------------------------------------------------------------
    # 4) 027 (GAPGMPHead + D2 physics + soft hierarchical fusion)
    # ------------------------------------------------------------------
    t0 = time.time()
    oof_w2 = np.zeros((n_src, 2), dtype=np.float64)
    oof_g1 = np.zeros(n_src, dtype=np.float64)
    oof_q2 = np.zeros((n_src, 3), dtype=np.float64)
    y_src_t = torch.from_numpy(np.array(y_map["source_oof"], copy=True)).long()
    x_phys_src = src[PCOLS].to_numpy(dtype=np.float64)

    for k, spd in enumerate(uniq_speeds):
        held = spd_src == spd
        # Train fold k GAPGMPHead on fmap_src_oof[~held] which was encoded strictly without speed k!
        # Wait: fmap_src_oof[held] was encoded by fold k's backbone; for fold k training set (~held),
        # encode src[~held] with fold_det_sds[k] or load W_fold{k} so feature extractor is strictly 3-speed OOF!
        m_fk = build_model("caresnet", in_channels=1, num_classes=5, length=4096).to(device)
        m_fk.load_state_dict(fold_det_sds[k], strict=True)
        _, fmap_tr_k = predict_model_probs(m_fk, sig_bank, src.loc[~held].reset_index(drop=True), device)
        h2_k = fit_gapgmp_head(fmap_tr_k, y_src_t[~held], epochs=epochs_h2, device=device, seed=seed + k)
        oof_w2[held] = score_gapgmp_head(h2_k, fmap_src_oof[held], device)
        torch.save(h2_k.state_dict(), ckpt_dir / f"gapgmp_fold{k}.pt")

        c_k = PHYS027.fit_coarse(x_phys_src[~held], y_map["source_oof"][~held], balanced=False)
        ts_k = PHYS027.fit_two_stage(x_phys_src[~held], y_map["source_oof"][~held])
        oof_g1[held] = c_k.predict_proba(PHYS027.transform(x_phys_src[held]))[:, 1]
        oof_q2[held] = PHYS027.predict_two_stage(ts_k, x_phys_src[held])

    h2_full = fit_gapgmp_head(fmap_src_full, y_src_t, epochs=epochs_h2, device=device, seed=seed)
    torch.save(h2_full.state_dict(), ckpt_dir / "gapgmp_full.pt")
    c_full = PHYS027.fit_coarse(x_phys_src, y_map["source_oof"], balanced=False)
    ts_full = PHYS027.fit_two_stage(x_phys_src, y_map["source_oof"])

    raw_027 = {"source_oof": FUS027.fuse_soft(oof_g1, oof_q2, oof_w2)}
    for sp in ("calib", "test", "test_ood"):
        w2_sp = score_gapgmp_head(h2_full, fmap_targets[sp], device)
        xp_sp = frames[sp][PCOLS].to_numpy(dtype=np.float64)
        g_sp = c_full.predict_proba(PHYS027.transform(xp_sp))[:, 1]
        q_sp = PHYS027.predict_two_stage(ts_full, xp_sp)
        raw_027[sp] = FUS027.fuse_soft(g_sp, q_sp, w2_sp)
    t_027 = fit_post_temperature(raw_027["calib"], y_map["calib"])
    probs_by_model["027_GAPGMP_D2"] = {sp: apply_temperature(raw_027[sp], t_027) for sp in frames}
    t_027_sec = time.time() - t0
    print(f"[scale={scale_name}] 027 done in {t_027_sec:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # 5) Dual Metrics Evaluation & Artifact Saving
    # ------------------------------------------------------------------
    rows = []
    for mname, p_dict in probs_by_model.items():
        u_dict = u_epi_by_model.get(mname, {})
        rec_dec = record_decision_metrics(frames, p_dict)
        for sp in ("source_oof", "calib", "test", "test_ood"):
            np.savez_compressed(sdir / f"{mname}_{sp}.npz", prob=p_dict[sp], y_true=y_map[sp])
            cls_m = classification_metrics(y_map[sp], p_dict[sp], files_map[sp])
            tru_m = trustworthiness_metrics(y_map[sp], p_dict[sp], u_epi=u_dict.get(sp))
            rows.append({
                "scale": scale_name,
                "model": mname,
                "split": sp,
                "n_windows": cls_m["n_windows"],
                "n_files": cls_m["n_files"],
                # Classification
                "window_acc": cls_m["window_acc"],
                "macro_f1": cls_m["macro_f1"],
                "file_vote_correct": cls_m["file_vote_correct"],
                "file_prob_correct": cls_m["file_prob_correct"],
                "broken_harm": cls_m["broken_harm"],
                "healthy_recall": cls_m["healthy_recall"],
                "broken_recall": cls_m["broken_recall"],
                "missing_tooth_recall": cls_m["missing_tooth_recall"],
                "root_crack_recall": cls_m["root_crack_recall"],
                "wear_recall": cls_m["wear_recall"],
                "wear_precision": cls_m["wear_precision"],
                # Trustworthiness & Decision
                "ece": tru_m["ece"],
                "nll": tru_m["nll"],
                "brier": tru_m["brier"],
                "err_auroc_msp": tru_m["err_auroc_msp"],
                "err_auprc_msp": tru_m["err_auprc_msp"],
                "aurc_msp": tru_m["aurc_msp"],
                "msp_risk@80": tru_m["msp_risk@80"],
                "err_auroc_epi": tru_m.get("err_auroc_epi"),
                "aurc_epi": tru_m.get("aurc_epi"),
                "rec_acc_B": rec_dec[sp]["record_acc_schemeB"],
                "rec_cov": rec_dec[sp]["coverage"],
                "rec_review_rate": rec_dec[sp]["human_review_rate"],
                "rec_sel_risk": rec_dec[sp]["selective_risk"],
                "rec_cost": rec_dec[sp]["policy_cost"],
            })

    df_out = pd.DataFrame(rows)
    df_out.to_csv(sdir / "comparison.csv", index=False)
    done_payload = {
        "scale": scale_name,
        "counts": {sp: len(frames[sp]) for sp in frames},
        "config": {"epochs_w": epochs_w, "epochs_a1": epochs_a1, "epochs_h2": epochs_h2, "batch_size_w": bs_w, "seed": seed},
        "temperatures": {"T_W": tw, "T_024_E2b": t_e2b, "T_025_A1": tw_a1, "T_025_C1": t_c1, "T_027": t_027},
        "steps": {"W_det": w_steps_total, "025_A1": a1_steps_total},
        "timings_sec": {"W_det": round(t_w_sec, 1), "024_E2b": round(t_e2b_sec, 1), "025": round(t_025_sec, 1), "027": round(t_027_sec, 1), "total": round(time.time() - t_scale, 1)},
        "rows": rows,
    }
    (sdir / "done.json").write_text(json.dumps(done_payload, indent=2), encoding="utf-8")
    return done_payload


def _df_to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    return "\n".join([
        "| " + " | ".join(str(c) for c in cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
        *["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False, name=None)],
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=THIS_DIR / "cache")
    ap.add_argument("--output", type=Path, default=THIS_DIR / "outputs" / "scale_ladder")
    ap.add_argument("--scales", nargs="+", default=["300", "1000", "2000", "4000", "all_valid"])
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    a.output.mkdir(parents=True, exist_ok=True)
    meta_df = pd.read_csv(a.cache_dir / "all_valid_meta.csv")
    phys_all = np.load(a.cache_dir / "all_valid_physics.npy")
    scale_indices = json.loads((a.cache_dir / "scale_indices.json").read_text(encoding="utf-8"))
    sig_bank = load_signal_bank(a.cache_dir, meta_df)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[scale_ladder] Loaded {len(sig_bank)} signals, {len(meta_df)} total windows, device={device}", flush=True)

    all_rows = []
    timings = {}
    for sname in a.scales:
        res = run_scale(
            sname, meta_df, phys_all, scale_indices[sname], sig_bank,
            a.output, device, overwrite=a.overwrite,
        )
        all_rows.extend(res["rows"])
        timings[sname] = res["timings_sec"]

    summary_df = pd.DataFrame(all_rows)
    summary_df.to_csv(a.output / "summary.csv", index=False)

    cls_cols = ["scale", "split", "model", "n_windows", "window_acc", "macro_f1", "file_vote_correct", "broken_harm", "healthy_recall", "wear_recall"]
    tru_cols = ["scale", "split", "model", "ece", "nll", "brier", "err_auroc_msp", "aurc_msp", "rec_acc_B", "rec_cov", "rec_review_rate", "rec_cost"]
    md = [
        "# Full-Data Scale Ladder Results (`300 -> 1000 -> 2000 -> 4000 -> all_valid`)",
        "",
        f"> Device: `{device}` (`{torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}`). Note: `test_ood` is exploratory.",
        "",
        "## 1. Classification Performance",
        "",
        _df_to_md(summary_df[summary_df["split"].isin(["source_oof", "test", "test_ood"])][cls_cols]),
        "",
        "## 2. Trustworthiness & Operational Decisions (Separated)",
        "",
        _df_to_md(summary_df[summary_df["split"].isin(["source_oof", "test", "test_ood"])][tru_cols]),
    ]
    (a.output / "SUMMARY.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (a.output / "timings.json").write_text(json.dumps(timings, indent=2), encoding="utf-8")
    print(f"[scale_ladder] All requested scales complete -> {a.output}", flush=True)


if __name__ == "__main__":
    main()
