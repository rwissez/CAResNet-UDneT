"""Evaluate B0..B6 baselines (including adapted reference-paper Xia et al. 2026 Info 17(10) 938 fusion)
across both native-scale and fixed common 300-window evaluation sets.

Strict guardrails:
- Reuses saved checkpoints and .npz probabilities without retraining neural networks.
- Can run safely on CPU (--device cpu) while GPU training runs elsewhere.
- Never uses test or exploratory test_ood labels for fitting, calibration, or threshold selection.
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
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
THIS_DIR = Path(__file__).resolve().parent
for p in (str(ROOT), str(THIS_DIR), str(ROOT / "024"), str(ROOT / "025"), str(ROOT / "027")):
    if p not in sys.path:
        sys.path.insert(0, p)

from data_025 import load_or_build_window_cache  # noqa: E402
from hierarchical_propagation import propagate_joint_hierarchical  # noqa: E402
from mc_caresnet import MCCAResNet  # noqa: E402
from metrics_suite import classification_metrics, record_decision_metrics, trustworthiness_metrics  # noqa: E402
from physics_laplace import PhysicsLaplaceModel  # noqa: E402
from routing_factorized import NAMES, apply_temperature, factorized_posterior, fit_post_temperature  # noqa: E402
from windgear.models import build_model  # noqa: E402
from windgear.uncertainty.epistemic import disable_mc_dropout, enable_mc_dropout  # noqa: E402


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


T021 = _load_mod("t021_rb", ROOT / "021/train.py")
NW024 = _load_mod("nw024_rb", ROOT / "024/nested_wear.py")
HEADS027 = _load_mod("heads027_rb", ROOT / "027/waveform_heads.py")
PHYS027 = _load_mod("phys027_rb", ROOT / "027/physics_specialized.py")
FUS027 = _load_mod("fus027_rb", ROOT / "027/hierarchical_fusion.py")
PCOLS = list(T021.PCOLS)


def confidence_adaptive_fusion(p_w: np.ndarray, p_p: np.ndarray, eps: float = 1e-12) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reference-paper equation (Xia, Wang, & Wan, Information 2026, 17(10), 938):
       C_P = max(p_P), C_W = max(p_W), lambda = C_P / (C_P + C_W),
       p_final = lambda * p_P + (1 - lambda) * p_W
    """
    pw = np.clip(np.asarray(p_w, dtype=np.float64), eps, 1.0)
    pw /= pw.sum(axis=1, keepdims=True)
    pp = np.clip(np.asarray(p_p, dtype=np.float64), eps, 1.0)
    pp /= pp.sum(axis=1, keepdims=True)
    cw = pw.max(axis=1)
    cp = pp.max(axis=1)
    lam = cp / np.clip(cp + cw, eps, None)
    p_final = lam[:, None] * pp + (1.0 - lam[:, None]) * pw
    p_final = np.clip(p_final, eps, 1.0)
    p_final /= p_final.sum(axis=1, keepdims=True)
    return p_final, lam, cp, cw


def equal_fusion(p_w: np.ndarray, p_p: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    pw = np.clip(np.asarray(p_w, dtype=np.float64), eps, 1.0)
    pw /= pw.sum(axis=1, keepdims=True)
    pp = np.clip(np.asarray(p_p, dtype=np.float64), eps, 1.0)
    pp /= pp.sum(axis=1, keepdims=True)
    p = 0.5 * pw + 0.5 * pp
    p /= p.sum(axis=1, keepdims=True)
    return p


def _load_sig_bank(meta_df: pd.DataFrame) -> dict[str, np.ndarray]:
    return {rel: np.load(ROOT / rel, mmap_mode="r") for rel in meta_df["sig0_path"].unique()}


def _iter_batches(sig_bank: dict[str, np.ndarray], df: pd.DataFrame, batch_size: int = 256):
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
def _infer_det_and_pooled(ckpt_path: Path, sig_bank: dict[str, np.ndarray], df: pd.DataFrame, device: torch.device) -> tuple[np.ndarray, torch.Tensor]:
    model = build_model("caresnet", in_channels=1, num_classes=5, length=4096).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True), strict=True)
    model.eval()
    probs, pools = [], []
    use_amp = device.type == "cuda"
    for xb in _iter_batches(sig_bank, df, batch_size=256):
        xb = xb.to(device)
        with torch.amp.autocast("cuda", enabled=use_amp):
            fmap = model.forward_feature_map(xb)
            logits = model.fc(fmap.flatten(1))
            pool = torch.cat([fmap.mean(-1), fmap.amax(-1)], dim=1)
        pr = F.softmax(logits.float(), dim=-1).cpu().numpy().astype(np.float64)
        pr = np.clip(pr, 1e-12, 1.0)
        pr /= pr.sum(axis=1, keepdims=True)
        probs.append(pr)
        pools.append(pool.float().cpu())
    return np.concatenate(probs, axis=0), torch.cat(pools, dim=0)


def _mc_forward_from_s2(model: MCCAResNet, h_s2: torch.Tensor) -> torch.Tensor:
    h = model.drop_s2(h_s2)
    h = model.backbone.stage3[0](h)
    h = model.backbone.stage3[1](h)
    h = model.drop_s3a(model.backbone.stage3[2](h))
    h = model.drop_s3b(model.backbone.stage3[3](h))
    return model.forward_logits_from_map(h)


@torch.no_grad()
def _infer_mc_a1(ckpt_path: Path, sig_bank: dict[str, np.ndarray], df: pd.DataFrame, device: torch.device, n_mc: int = 30, seed: int = 200) -> np.ndarray:
    model = MCCAResNet(0.10, 0.15, 0.20).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True), strict=True)
    model.eval()
    use_amp = device.type == "cuda"
    probs_m = np.zeros((n_mc, len(df), 5), dtype=np.float64)
    torch.manual_seed(seed)
    off = 0
    for xb in _iter_batches(sig_bank, df, batch_size=256):
        xb = xb.to(device)
        bsz = len(xb)
        disable_mc_dropout(model)
        with torch.amp.autocast("cuda", enabled=use_amp):
            h_s2 = model.backbone.stage2(model.backbone.stage1(model.backbone.stem(xb)))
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
    return probs_m


@torch.no_grad()
def _infer_gapgmp(ckpt_path: Path, pooled: torch.Tensor, device: torch.device) -> np.ndarray:
    head = HEADS027.GAPGMPHead().to(device)
    head.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True), strict=True)
    head.eval()
    return np.concatenate([head.classifier(x.to(device)).softmax(1).cpu().numpy() for x in pooled.split(1024)], axis=0)


def _assemble_scale_frames(meta_df: pd.DataFrame, phys_all: np.ndarray, scale_idx: dict[str, list[int]]) -> dict[str, pd.DataFrame]:
    split_map = {"train": "source_oof", "calib": "calib", "test": "test", "test_ood": "test_ood"}
    frames = {}
    for raw_sp, sp in split_map.items():
        idxs = np.asarray(scale_idx[raw_sp], dtype=np.int64)
        df_sp = meta_df.iloc[idxs].reset_index(drop=True).copy()
        df_phys = pd.DataFrame(phys_all[idxs], columns=PCOLS)
        frames[sp] = pd.concat([df_sp, df_phys], axis=1)
    return frames


def _fit_physics_p(src: pd.DataFrame, target_frames: dict[str, pd.DataFrame]) -> tuple[dict[str, np.ndarray], object]:
    spd_src = src["speed"].to_numpy(dtype=float)
    uniq_speeds = sorted(np.unique(spd_src).tolist())
    p_raw = {"source_oof": np.zeros((len(src), 5), dtype=np.float64)}
    for spd in uniq_speeds:
        held = spd_src == spd
        mp = T021.fit_p(src.loc[~held])
        p_raw["source_oof"][held] = mp.predict_proba(T021.physics_x(src.loc[held]))
    full_p = T021.fit_p(src)
    for sp, df in target_frames.items():
        if sp != "source_oof":
            p_raw[sp] = full_p.predict_proba(T021.physics_x(df))
    return p_raw, full_p


def _evaluate_bundle(
    tag: str,
    eval_protocol: str,
    frames: dict[str, pd.DataFrame],
    model_probs: dict[str, dict[str, np.ndarray]],
    splits: tuple[str, ...],
    extra_meta: dict[tuple[str, str], dict] | None = None,
) -> tuple[list[dict], list[dict]]:
    rows = []
    lam_rows = []
    y_map = {sp: frames[sp]["y_true"].to_numpy(dtype=int) for sp in frames}
    files_map = {sp: frames[sp]["file"].to_numpy() for sp in frames}

    for mname, p_dict in model_probs.items():
        rec_dec = record_decision_metrics(frames, p_dict)
        for sp in splits:
            cls_m = classification_metrics(y_map[sp], p_dict[sp], files_map[sp])
            tru_m = trustworthiness_metrics(y_map[sp], p_dict[sp])
            pc = cls_m["per_class"]
            row = {
                "protocol": eval_protocol,
                "scale": tag,
                "model": mname,
                "split": sp,
                "n_windows": cls_m["n_windows"],
                "n_files": cls_m["n_files"],
                "window_acc": cls_m["window_acc"],
                "macro_f1": cls_m["macro_f1"],
                "file_vote_acc": cls_m["file_vote_acc"],
                "file_prob_acc": cls_m["file_prob_acc"],
                "file_vote_correct": cls_m["file_vote_correct"],
                "file_prob_correct": cls_m["file_prob_correct"],
                "broken_harm": cls_m["broken_harm"],
                "healthy_precision": pc["healthy"]["precision"],
                "healthy_recall": pc["healthy"]["recall"],
                "broken_precision": pc["broken"]["precision"],
                "broken_recall": pc["broken"]["recall"],
                "missing_tooth_precision": pc["missing_tooth"]["precision"],
                "missing_tooth_recall": pc["missing_tooth"]["recall"],
                "root_crack_precision": pc["root_crack"]["precision"],
                "root_crack_recall": pc["root_crack"]["recall"],
                "wear_precision": pc["wear"]["precision"],
                "wear_recall": pc["wear"]["recall"],
                "ece": tru_m["ece"],
                "nll": tru_m["nll"],
                "brier": tru_m["brier"],
                "err_auroc_msp": tru_m["err_auroc_msp"],
                "err_auprc_msp": tru_m["err_auprc_msp"],
                "aurc_msp": tru_m["aurc_msp"],
                "msp_risk@80": tru_m["msp_risk@80"],
                "rec_acc_B": rec_dec[sp]["record_acc_schemeB"],
                "rec_cov": rec_dec[sp]["coverage"],
                "rec_review_rate": rec_dec[sp]["human_review_rate"],
                "rec_sel_risk": rec_dec[sp]["selective_risk"],
                "rec_cost": rec_dec[sp]["policy_cost"],
                "always_accept_cost": rec_dec[sp]["always_accept_cost"],
            }
            if extra_meta and (mname, sp) in extra_meta:
                lam_rows.append({"protocol": eval_protocol, "scale": tag, "model": mname, "split": sp, **extra_meta[(mname, sp)]})
            rows.append(row)
    return rows, lam_rows


def _lam_diagnostics(p_w: np.ndarray, p_p: np.ndarray, y: np.ndarray, lam: np.ndarray, cp: np.ndarray, cw: np.ndarray) -> dict:
    wear_m = y == 4
    hlth_m = y == 0
    return {
        "lambda_mean": round(float(lam.mean()), 4),
        "lambda_std": round(float(lam.std()), 4),
        "lambda_wear_mean": round(float(lam[wear_m].mean()), 4) if wear_m.any() else None,
        "lambda_healthy_mean": round(float(lam[hlth_m].mean()), 4) if hlth_m.any() else None,
        "mean_cp": round(float(cp.mean()), 4),
        "mean_cw": round(float(cw.mean()), 4),
        "cp_wear_mean": round(float(cp[wear_m].mean()), 4) if wear_m.any() else None,
        "cw_wear_mean": round(float(cw[wear_m].mean()), 4) if wear_m.any() else None,
    }


@torch.no_grad()
def eval_frozen_300_anchor(device: torch.device) -> tuple[list[dict], list[dict]]:
    """Evaluate exact frozen 015/024/025/027 300-window anchor across B0..B6."""
    pipeline = ROOT / "015/b/outputs_40/pipeline"
    features = ROOT / "024/outputs/features_300"
    phys = {s: pd.read_csv(features / f"{s}.csv") for s in ("train", "calib", "test", "test_ood")}
    wave = {s: pd.read_csv(pipeline / "A" / f"{s}.csv") for s in ("calib", "test", "test_ood")}
    oof = T021.load_oof(pipeline / "oof")
    frames = {"source_oof": T021.joined(oof, phys["train"])}
    for s in ("calib", "test", "test_ood"):
        frames[s] = T021.joined(wave[s], phys[s])
    for sp in frames:
        frames[sp]["window_sha256"] = frames[sp]["window_sha256_w"]

    y_map = {sp: frames[sp]["y_true"].to_numpy(dtype=int) for sp in frames}
    src = frames["source_oof"]
    spd_src = src["speed"].to_numpy(dtype=float)
    uniq_speeds = sorted(np.unique(spd_src).tolist())

    w_raw = {sp: T021.w_prob(frames[sp]) for sp in frames}
    tw = T021.temperature(w_raw["calib"], y_map["calib"])
    w_cal = {sp: T021.calibrate(w_raw[sp], tw) for sp in frames}

    p_raw, _ = _fit_physics_p(src, frames)
    tp = T021.temperature(p_raw["calib"], y_map["calib"])
    p_cal = {sp: T021.calibrate(p_raw[sp], tp) for sp in frames}

    # Equal and Reference-Paper fusions (raw & calibrated)
    b2_raw, b2_cal, b3_raw, b3_cal = {}, {}, {}, {}
    extra = {}
    for sp in frames:
        b2_raw[sp] = equal_fusion(w_raw[sp], p_raw[sp])
        b2_cal[sp] = equal_fusion(w_cal[sp], p_cal[sp])
        pf_r, lam_r, cp_r, cw_r = confidence_adaptive_fusion(w_raw[sp], p_raw[sp])
        pf_c, lam_c, cp_c, cw_c = confidence_adaptive_fusion(w_cal[sp], p_cal[sp])
        b3_raw[sp], b3_cal[sp] = pf_r, pf_c
        extra[("B3_ref_conf_raw", sp)] = _lam_diagnostics(w_raw[sp], p_raw[sp], y_map[sp], lam_r, cp_r, cw_r)
        extra[("B3_ref_conf_cal", sp)] = _lam_diagnostics(w_cal[sp], p_cal[sp], y_map[sp], lam_c, cp_c, cw_c)

    # B4: exact frozen 024_E2b
    src_e1 = src.copy()
    src_e1["p_pred"] = p_cal["source_oof"].argmax(axis=1)
    wb_full, wb_cols, _, oof_e1, _ = NW024.fit_deploy_wear_model(src_e1, gate_col="p_pred", base_col="p_pred")
    oof_wmap = dict(zip(oof_e1["sample_id"], oof_e1["wear_score"]))
    wear_scores = {"source_oof": np.array([oof_wmap[s] for s in src["sample_id"]], dtype=float)}
    for sp in ("calib", "test", "test_ood"):
        wear_scores[sp] = NW024.predict(wb_full, frames[sp], wb_cols)
    e2b_raw = {sp: factorized_posterior(w_raw[sp], p_raw[sp], q_wear=wear_scores[sp]) for sp in frames}
    t_e2b = fit_post_temperature(e2b_raw["calib"], y_map["calib"])
    b4_e2b = {sp: apply_temperature(e2b_raw[sp], t_e2b) for sp in frames}

    # B5: exact frozen 025_C1 (recomputed deterministically from frozen 025/outputs/checkpoints/A1_partial_*.pt)
    win_cache = load_or_build_window_cache(pipeline=pipeline, features=features)
    n_mc, n_alea = 30, 16
    w_a1_mc = {"source_oof": np.zeros((n_mc, len(src), 5), dtype=np.float64)}
    for k, spd in enumerate(uniq_speeds):
        held = spd_src == spd
        m_k = MCCAResNet(0.10, 0.15, 0.20).to(device)
        m_k.load_state_dict(torch.load(ROOT / f"025/outputs/checkpoints/A1_partial_fold{k}.pt", map_location=device, weights_only=True))
        m_k.eval()
        enable_mc_dropout(m_k)
        torch.manual_seed(k)
        xt = torch.from_numpy(np.asarray(win_cache["source_oof"]["x"][held], dtype=np.float32))
        for i0 in range(0, len(xt), 256):
            xb = xt[i0 : i0 + 256].to(device)
            disable_mc_dropout(m_k)
            h_s2 = m_k.backbone.stage2(m_k.backbone.stage1(m_k.backbone.stem(xb)))
            enable_mc_dropout(m_k)
            for m in range(n_mc):
                pr = F.softmax(_mc_forward_from_s2(m_k, h_s2).float(), dim=-1).cpu().numpy().astype(np.float64)
                pr = np.clip(pr, 1e-12, 1.0)
                w_a1_mc["source_oof"][m, np.flatnonzero(held)[i0 : i0 + len(xb)]] = pr / pr.sum(axis=1, keepdims=True)
    m_full = MCCAResNet(0.10, 0.15, 0.20).to(device)
    m_full.load_state_dict(torch.load(ROOT / "025/outputs/checkpoints/A1_partial_full.pt", map_location=device, weights_only=True))
    m_full.eval()
    for sp in ("calib", "test", "test_ood"):
        torch.manual_seed(200)
        xt = torch.from_numpy(np.asarray(win_cache[sp]["x"], dtype=np.float32))
        arr = np.zeros((n_mc, len(xt), 5), dtype=np.float64)
        for i0 in range(0, len(xt), 256):
            xb = xt[i0 : i0 + 256].to(device)
            disable_mc_dropout(m_full)
            h_s2 = m_full.backbone.stage2(m_full.backbone.stage1(m_full.backbone.stem(xb)))
            enable_mc_dropout(m_full)
            for m in range(n_mc):
                pr = F.softmax(_mc_forward_from_s2(m_full, h_s2).float(), dim=-1).cpu().numpy().astype(np.float64)
                pr = np.clip(pr, 1e-12, 1.0)
                arr[m, i0 : i0 + len(xb)] = pr / pr.sum(axis=1, keepdims=True)
        w_a1_mc[sp] = arr

    phys_lap = {"source_oof": {"p_samples": np.zeros((n_mc, len(src), 5)), "q_wb_samples": np.zeros((n_mc, len(src)))}}
    for k, spd in enumerate(uniq_speeds):
        held = spd_src == spd
        pl_k = PhysicsLaplaceModel(c_reg=0.1).fit(src.loc[~held])
        sm_k = pl_k.sample_posteriors(src.loc[held], m_samples=n_mc, s_jitter=n_alea, seed=k)
        phys_lap["source_oof"]["p_samples"][:, held] = sm_k["p_samples"]
        phys_lap["source_oof"]["q_wb_samples"][:, held] = sm_k["q_wb_samples"]
    pl_full = PhysicsLaplaceModel(c_reg=0.1).fit(src)
    for sp in ("calib", "test", "test_ood"):
        phys_lap[sp] = pl_full.sample_posteriors(frames[sp], m_samples=n_mc, s_jitter=n_alea, seed=50)

    hier = {sp: propagate_joint_hierarchical(w_a1_mc[sp], phys_lap[sp]["p_samples"], phys_lap[sp]["q_wb_samples"]) for sp in frames}
    cal_c1_mean = np.clip(hier["calib"]["p_hier_samples"].mean(axis=0), 1e-12, 1.0)
    cal_c1_mean /= cal_c1_mean.sum(axis=1, keepdims=True)
    t_c1 = fit_post_temperature(cal_c1_mean, y_map["calib"])
    b5_c1 = {}
    for sp in frames:
        draws = np.stack([apply_temperature(hier[sp]["p_hier_samples"][m], t_c1) for m in range(n_mc)], axis=0)
        pm = np.clip(draws.mean(axis=0), 1e-12, 1.0)
        pm /= pm.sum(axis=1, keepdims=True)
        b5_c1[sp] = pm

    # B6: exact frozen 027 E_D2_soft_W_A
    b6_027 = {}
    for sp in frames:
        pz = np.load(ROOT / f"027/outputs/formal_20261210/E_D2_soft_W_A_{sp}.npz", allow_pickle=True)
        sids = pz["sample_id"].astype(str)
        idx_map = {sid: i for i, sid in enumerate(sids)}
        order = np.asarray([idx_map[sid] for sid in frames[sp]["sample_id"].astype(str)])
        b6_027[sp] = pz["probability"][order]

    models = {
        "B0_W_only": w_cal,
        "B1_P_only_raw": p_raw,
        "B1_P_only_cal": p_cal,
        "B2_equal_raw": b2_raw,
        "B2_equal_cal": b2_cal,
        "B3_ref_conf_raw": b3_raw,
        "B3_ref_conf_cal": b3_cal,
        "B4_024_E2b": b4_e2b,
        "B5_025_C1": b5_c1,
        "B6_027_GAPGMP_D2": b6_027,
    }
    return _evaluate_bundle("frozen_300", "fixed_eval300", frames, models, ("source_oof", "calib", "test", "test_ood"), extra)


def run_scale_baselines(
    scale_name: str,
    meta_df: pd.DataFrame,
    phys_all: np.ndarray,
    scale_indices: dict,
    sig_bank: dict[str, np.ndarray],
    ladder_dir: Path,
    device: torch.device,
) -> tuple[list[dict], list[dict]]:
    sdir = ladder_dir / f"scale_{scale_name}"
    done = json.loads((sdir / "done.json").read_text(encoding="utf-8"))
    temps = done["temperatures"]
    tw = float(temps["T_W"])
    t_e2b = float(temps["T_024_E2b"])

    # --- 1) NATIVE SCALE EVALUATION ---
    frames = _assemble_scale_frames(meta_df, phys_all, scale_indices[scale_name])
    splits = ("source_oof", "calib", "test", "test_ood")
    y_map = {sp: frames[sp]["y_true"].to_numpy(dtype=int) for sp in splits}
    src = frames["source_oof"]

    p_raw, full_p = _fit_physics_p(src, frames)
    tp = T021.temperature(p_raw["calib"], y_map["calib"])
    p_cal = {sp: T021.calibrate(p_raw[sp], tp) for sp in splits}

    # Recover w_cal & w_raw from saved W_CAResNet_{split}.npz
    w_cal, w_raw, b4_saved, b5_saved, b6_saved = {}, {}, {}, {}, {}
    for sp in splits:
        w_cal[sp] = np.load(sdir / f"W_CAResNet_{sp}.npz")["prob"]
        w_raw[sp] = apply_temperature(w_cal[sp], 1.0 / tw)
        b4_saved[sp] = np.load(sdir / f"024_E2b_{sp}.npz")["prob"]
        b5_saved[sp] = np.load(sdir / f"025_C1_{sp}.npz")["prob"]
        b6_saved[sp] = np.load(sdir / f"027_GAPGMP_D2_{sp}.npz")["prob"]

    # Verify raw W recovery on test split by recomputing E2b
    src_e1 = src.copy()
    src_e1["p_pred"] = p_cal["source_oof"].argmax(axis=1)
    src_e1["sample_id"] = src_e1["global_idx"].astype(str)
    src_e1["window_sha256"] = src_e1["global_idx"].astype(str)
    wb_full, wb_cols, _, _, _ = NW024.fit_deploy_wear_model(src_e1, gate_col="p_pred", base_col="p_pred")
    wear_cal = NW024.predict(wb_full, frames["calib"], wb_cols)
    e2b_check = apply_temperature(factorized_posterior(w_raw["calib"], p_raw["calib"], q_wear=wear_cal), t_e2b)
    rec_err = float(np.max(np.abs(e2b_check - b4_saved["calib"])))
    print(f"[scale={scale_name}] p_W_raw recovery max E2b diff on calib = {rec_err:.3e}", flush=True)

    b2_raw, b2_cal, b3_raw, b3_cal = {}, {}, {}, {}
    extra_nat = {}
    for sp in splits:
        b2_raw[sp] = equal_fusion(w_raw[sp], p_raw[sp])
        b2_cal[sp] = equal_fusion(w_cal[sp], p_cal[sp])
        pf_r, lam_r, cp_r, cw_r = confidence_adaptive_fusion(w_raw[sp], p_raw[sp])
        pf_c, lam_c, cp_c, cw_c = confidence_adaptive_fusion(w_cal[sp], p_cal[sp])
        b3_raw[sp], b3_cal[sp] = pf_r, pf_c
        extra_nat[("B3_ref_conf_raw", sp)] = _lam_diagnostics(w_raw[sp], p_raw[sp], y_map[sp], lam_r, cp_r, cw_r)
        extra_nat[("B3_ref_conf_cal", sp)] = _lam_diagnostics(w_cal[sp], p_cal[sp], y_map[sp], lam_c, cp_c, cw_c)

    nat_models = {
        "B0_W_only": w_cal,
        "B1_P_only_raw": p_raw,
        "B1_P_only_cal": p_cal,
        "B2_equal_raw": b2_raw,
        "B2_equal_cal": b2_cal,
        "B3_ref_conf_raw": b3_raw,
        "B3_ref_conf_cal": b3_cal,
        "B4_024_E2b": b4_saved,
        "B5_025_C1": b5_saved,
        "B6_027_GAPGMP_D2": b6_saved,
    }
    nat_rows, nat_lams = _evaluate_bundle(scale_name, "native_scale", frames, nat_models, splits, extra_nat)

    # --- 2) FIXED COMMON 300-WINDOW TARGET EVALUATION (calib/test/test_ood) ---
    # Re-evaluate full-source trained models on identical 300-window target set (1500/1500/3000)
    fixed_frames = _assemble_scale_frames(meta_df, phys_all, scale_indices["300"])
    t_splits = ("calib", "test", "test_ood")
    y_fix = {sp: fixed_frames[sp]["y_true"].to_numpy(dtype=int) for sp in t_splits}

    ckpt_dir = sdir / "checkpoints"
    fw_raw, f_pools = {}, {}
    for sp in t_splits:
        fw_raw[sp], f_pools[sp] = _infer_det_and_pooled(ckpt_dir / "W_full.pt", sig_bank, fixed_frames[sp], device)
    tw_fix = T021.temperature(fw_raw["calib"], y_fix["calib"])
    fw_cal = {sp: T021.calibrate(fw_raw[sp], tw_fix) for sp in t_splits}

    fp_raw = {sp: full_p.predict_proba(T021.physics_x(fixed_frames[sp])) for sp in t_splits}
    tp_fix = T021.temperature(fp_raw["calib"], y_fix["calib"])
    fp_cal = {sp: T021.calibrate(fp_raw[sp], tp_fix) for sp in t_splits}

    fb2_raw, fb2_cal, fb3_raw, fb3_cal = {}, {}, {}, {}
    extra_fix = {}
    for sp in t_splits:
        fb2_raw[sp] = equal_fusion(fw_raw[sp], fp_raw[sp])
        fb2_cal[sp] = equal_fusion(fw_cal[sp], fp_cal[sp])
        pf_r, lam_r, cp_r, cw_r = confidence_adaptive_fusion(fw_raw[sp], fp_raw[sp])
        pf_c, lam_c, cp_c, cw_c = confidence_adaptive_fusion(fw_cal[sp], fp_cal[sp])
        fb3_raw[sp], fb3_cal[sp] = pf_r, pf_c
        extra_fix[("B3_ref_conf_raw", sp)] = _lam_diagnostics(fw_raw[sp], fp_raw[sp], y_fix[sp], lam_r, cp_r, cw_r)
        extra_fix[("B3_ref_conf_cal", sp)] = _lam_diagnostics(fw_cal[sp], fp_cal[sp], y_fix[sp], lam_c, cp_c, cw_c)

    # B4 E2b on fixed300
    fwear = {sp: NW024.predict(wb_full, fixed_frames[sp], wb_cols) for sp in t_splits}
    fe2b_raw = {sp: factorized_posterior(fw_raw[sp], fp_raw[sp], q_wear=fwear[sp]) for sp in t_splits}
    te2b_fix = fit_post_temperature(fe2b_raw["calib"], y_fix["calib"])
    fb4 = {sp: apply_temperature(fe2b_raw[sp], te2b_fix) for sp in t_splits}

    # B5 C1 on fixed300 (full_pl + A1_full)
    pl_full = PhysicsLaplaceModel(c_reg=0.1).fit(src)
    fb5_raw = {}
    for sp in t_splits:
        w_mc_sp = _infer_mc_a1(ckpt_dir / "A1_full.pt", sig_bank, fixed_frames[sp], device, n_mc=30, seed=200)
        pl_sp = pl_full.sample_posteriors(fixed_frames[sp], m_samples=30, s_jitter=16, seed=50)
        fb5_raw[sp] = propagate_joint_hierarchical(w_mc_sp, pl_sp["p_samples"], pl_sp["q_wb_samples"])["p_hier_samples"]
    c1_cal_m = np.clip(fb5_raw["calib"].mean(axis=0), 1e-12, 1.0)
    c1_cal_m /= c1_cal_m.sum(axis=1, keepdims=True)
    tc1_fix = fit_post_temperature(c1_cal_m, y_fix["calib"])
    fb5 = {}
    for sp in t_splits:
        draws = np.stack([apply_temperature(fb5_raw[sp][m], tc1_fix) for m in range(30)], axis=0)
        pm = np.clip(draws.mean(axis=0), 1e-12, 1.0)
        pm /= pm.sum(axis=1, keepdims=True)
        fb5[sp] = pm

    # B6 027 on fixed300
    x_phys_src = src[PCOLS].to_numpy(dtype=np.float64)
    c_full = PHYS027.fit_coarse(x_phys_src, y_map["source_oof"], balanced=False)
    ts_full = PHYS027.fit_two_stage(x_phys_src, y_map["source_oof"])
    fb6_raw = {}
    for sp in t_splits:
        w2_sp = _infer_gapgmp(ckpt_dir / "gapgmp_full.pt", f_pools[sp], device)
        xp_sp = fixed_frames[sp][PCOLS].to_numpy(dtype=np.float64)
        g_sp = c_full.predict_proba(PHYS027.transform(xp_sp))[:, 1]
        q_sp = PHYS027.predict_two_stage(ts_full, xp_sp)
        fb6_raw[sp] = FUS027.fuse_soft(g_sp, q_sp, w2_sp)
    t027_fix = fit_post_temperature(fb6_raw["calib"], y_fix["calib"])
    fb6 = {sp: apply_temperature(fb6_raw[sp], t027_fix) for sp in t_splits}

    fix_models = {
        "B0_W_only": fw_cal,
        "B1_P_only_raw": fp_raw,
        "B1_P_only_cal": fp_cal,
        "B2_equal_raw": fb2_raw,
        "B2_equal_cal": fb2_cal,
        "B3_ref_conf_raw": fb3_raw,
        "B3_ref_conf_cal": fb3_cal,
        "B4_024_E2b": fb4,
        "B5_025_C1": fb5,
        "B6_027_GAPGMP_D2": fb6,
    }
    fix_frames_eval = {sp: fixed_frames[sp] for sp in t_splits}
    fix_rows, fix_lams = _evaluate_bundle(scale_name, "fixed_eval300", fix_frames_eval, fix_models, t_splits, extra_fix)
    return nat_rows + fix_rows, nat_lams + fix_lams


def build_contribution_decomposition(df: pd.DataFrame) -> pd.DataFrame:
    """Compute marginal deltas isolating each research contribution."""
    rows = []
    for (proto, scale, sp), g in df.groupby(["protocol", "scale", "split"], sort=False):
        if sp not in ("test", "test_ood"):
            continue
        by_m = g.set_index("model")
        needed = {"B0_W_only", "B1_P_only_cal", "B2_equal_cal", "B3_ref_conf_raw", "B3_ref_conf_cal", "B4_024_E2b", "B5_025_C1", "B6_027_GAPGMP_D2"}
        if not needed.issubset(set(by_m.index)):
            continue
        best_single_acc = max(by_m.loc["B0_W_only", "window_acc"], by_m.loc["B1_P_only_cal", "window_acc"])
        comparisons = [
            ("1_physics_features_P_vs_W", "B1_P_only_cal", "B0_W_only", best_single_acc),
            ("2a_equal_fusion_vs_B0", "B2_equal_cal", "B0_W_only", best_single_acc),
            ("2b_ref_conf_raw_vs_B0", "B3_ref_conf_raw", "B0_W_only", best_single_acc),
            ("2c_ref_conf_cal_vs_best_single", "B3_ref_conf_cal", "B1_P_only_cal", best_single_acc),
            ("3_hier_024E2b_vs_ref_conf_cal", "B4_024_E2b", "B3_ref_conf_cal", best_single_acc),
            ("4_specialized_027_vs_024E2b", "B6_027_GAPGMP_D2", "B4_024_E2b", best_single_acc),
            ("5_uncertainty_025C1_vs_024E2b", "B5_025_C1", "B4_024_E2b", best_single_acc),
        ]
        for step_name, tgt, ref, _ in comparisons:
            rows.append({
                "protocol": proto,
                "scale": scale,
                "split": sp,
                "contribution": step_name,
                "target": tgt,
                "baseline": ref,
                "d_window_acc": round(float(by_m.loc[tgt, "window_acc"] - by_m.loc[ref, "window_acc"]), 4),
                "d_macro_f1": round(float(by_m.loc[tgt, "macro_f1"] - by_m.loc[ref, "macro_f1"]), 4),
                "d_healthy_recall": round(float(by_m.loc[tgt, "healthy_recall"] - by_m.loc[ref, "healthy_recall"]), 4),
                "d_wear_recall": round(float(by_m.loc[tgt, "wear_recall"] - by_m.loc[ref, "wear_recall"]), 4),
                "d_broken_harm": int(by_m.loc[tgt, "broken_harm"] - by_m.loc[ref, "broken_harm"]),
                "d_nll": round(float(by_m.loc[tgt, "nll"] - by_m.loc[ref, "nll"]), 4),
                "d_ece": round(float(by_m.loc[tgt, "ece"] - by_m.loc[ref, "ece"]), 4),
                "d_aurc": round(float(by_m.loc[tgt, "aurc_msp"] - by_m.loc[ref, "aurc_msp"]), 4),
                "d_rec_cost": round(float(by_m.loc[tgt, "rec_cost"] - by_m.loc[ref, "rec_cost"]), 4),
            })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=THIS_DIR / "cache")
    ap.add_argument("--ladder-dir", type=Path, default=THIS_DIR / "outputs" / "scale_ladder")
    ap.add_argument("--out-dir", type=Path, default=THIS_DIR / "outputs" / "reference_baselines")
    ap.add_argument("--scales", nargs="+", default=["300", "1000", "2000", "4000", "all_valid"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--include-frozen", action="store_true", default=True)
    a = ap.parse_args()

    if a.device == "cpu":
        torch.set_num_threads(4)
    device = torch.device(a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    meta_df = pd.read_csv(a.cache_dir / "all_valid_meta.csv")
    phys_all = np.load(a.cache_dir / "all_valid_physics.npy")
    scale_indices = json.loads((a.cache_dir / "scale_indices.json").read_text(encoding="utf-8"))
    sig_bank = _load_sig_bank(meta_df)

    all_rows, all_lams = [], []
    if a.include_frozen:
        print("[ref_baselines] Evaluating frozen_300 anchor...", flush=True)
        fr_rows, fr_lams = eval_frozen_300_anchor(device)
        all_rows.extend(fr_rows)
        all_lams.extend(fr_lams)

    for sc in a.scales:
        done_path = a.ladder_dir / f"scale_{sc}" / "done.json"
        if not done_path.exists():
            print(f"[ref_baselines] Skipping incomplete scale={sc} (no done.json)", flush=True)
            continue
        print(f"[ref_baselines] Evaluating scale={sc} on {device}...", flush=True)
        sr, sl = run_scale_baselines(sc, meta_df, phys_all, scale_indices, sig_bank, a.ladder_dir, device)
        all_rows.extend(sr)
        all_lams.extend(sl)

    full_df = pd.DataFrame(all_rows)
    full_df.to_csv(a.out_dir / "all_baselines.csv", index=False)
    full_df[full_df["protocol"] == "native_scale"].to_csv(a.out_dir / "native_scale_comparison.csv", index=False)
    full_df[full_df["protocol"] == "fixed_eval300"].to_csv(a.out_dir / "fixed_eval300_comparison.csv", index=False)
    pd.DataFrame(all_lams).to_csv(a.out_dir / "lambda_diagnostics.csv", index=False)
    decomp_df = build_contribution_decomposition(full_df)
    decomp_df.to_csv(a.out_dir / "contribution_decomposition.csv", index=False)

    print(f"[ref_baselines] Completed in {time.time()-t0:.1f}s -> {a.out_dir}", flush=True)


if __name__ == "__main__":
    main()
