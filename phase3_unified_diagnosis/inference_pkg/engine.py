"""Standalone WindGear Phase 3 Unified Diagnostic Engine.

Fully self-contained inference engine consuming an exported `model_bundle/` directory.
Requires ZERO ground-truth labels, dataset split IDs, or historical caches.
Supports live progress_callback streaming for frontend UI integration.
"""
from __future__ import annotations

import json
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
from scipy.special import expit, logit

_ROOT_CAND = Path(__file__).resolve().parents[2]
if str(_ROOT_CAND) not in sys.path:
    sys.path.insert(0, str(_ROOT_CAND))

from windgear.models import build_model  # noqa: E402

from .preprocessing import (  # noqa: E402
    PCOLS_60,
    extract_16rev_reassess_physics,
    extract_centered_8rev_physics,
    extract_waveform_windows,
    load_raw_signal_and_metadata,
)
from .schema import CLASS_ORDER, MODEL_ID, MODEL_VERSION, SCHEMA_VERSION, InferenceReport  # noqa: E402

ORDER48_COLS = tuple(
    c for c in PCOLS_60 if not (c.endswith("_rms") or c.endswith("_crest") or c.endswith("_kurtosis") or c.endswith("_envelope_rms"))
)


class _GAPGMPHead(nn.Module):
    """Inline copy of 027/GAPGMPHead so inference_pkg has zero dependency on 027/."""

    def __init__(self) -> None:
        super().__init__()
        self.classifier = nn.Sequential(nn.LayerNorm(384), nn.Dropout(0.3), nn.Linear(384, 2))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.classifier(torch.cat([features.mean(-1), features.amax(-1)], 1))


def _fuse_from_node_logits(zc: np.ndarray, zm: np.ndarray, zw: np.ndarray, zg2: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    g1 = np.clip(expit(zc), eps, 1.0 - eps)
    qm = np.clip(expit(zm), eps, 1.0 - eps)
    qw = np.clip(expit(zw), eps, 1.0 - eps)
    q2 = np.clip(expit(zg2), eps, 1.0 - eps)
    out = np.zeros((*g1.shape, 5), dtype=np.float64)
    out[..., 0] = (1.0 - g1) * (1.0 - q2)
    out[..., 3] = (1.0 - g1) * q2
    out[..., 1] = g1 * (1.0 - qm) * (1.0 - qw)
    out[..., 2] = g1 * qm
    out[..., 4] = g1 * (1.0 - qm) * qw
    out = np.clip(out, eps, 1.0)
    out /= out.sum(axis=-1, keepdims=True)
    return out


def _js_div(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    pc = np.clip(p, eps, 1.0); pc /= pc.sum(axis=-1, keepdims=True)
    qc = np.clip(q, eps, 1.0); qc /= qc.sum(axis=-1, keepdims=True)
    m = 0.5 * (pc + qc)
    return np.clip(0.5 * ((pc * (np.log(pc) - np.log(m))).sum(-1) + (qc * (np.log(qc) - np.log(m))).sum(-1)), 0.0, None)


def _node_design_matrix(phys60: np.ndarray, speed_hz: float, node_params: dict, col_indices: np.ndarray) -> np.ndarray:
    u = np.log1p(phys60[:, col_indices].astype(np.float64))
    xs = (u - node_params["scaler_mean"][None, :]) / node_params["scaler_scale"][None, :]
    if node_params.get("speedproj_mode", "none") != "none":
        xs = xs - (float(speed_hz) - float(node_params["speed_mean"])) * node_params["beta_spd"][None, :]
    return np.concatenate([np.ones((len(xs), 1), dtype=np.float64), xs], axis=1)


def _sample_antithetic(xb: np.ndarray, theta: np.ndarray, cov: np.ndarray, fac: np.ndarray, m_samples: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu_z = xb @ theta
    var_z = np.clip(np.einsum("ni,ij,nj->n", xb, cov, xb), 0.0, None)
    sig_z = np.sqrt(var_z)
    rng = np.random.default_rng(seed)
    half = m_samples // 2
    xi_h = rng.standard_normal(size=(half, fac.shape[1]))
    xi = np.concatenate([xi_h, -xi_h], axis=0)
    thetas = theta[None, :] + xi @ fac.T
    return mu_z, sig_z, thetas @ xb.T


def _compute_snr_z(pm: np.ndarray, muc: np.ndarray, sigc: np.ndarray, mum: np.ndarray, sigm: np.ndarray, muw: np.ndarray, sigw: np.ndarray, mug2: np.ndarray, sigg2: np.ndarray) -> np.ndarray:
    pred = pm.argmax(axis=1)
    eps = 1e-8
    sc = np.abs(muc) / np.sqrt(sigc**2 + eps)
    sm = np.abs(mum) / np.sqrt(sigm**2 + eps)
    sw = np.abs(muw) / np.sqrt(sigw**2 + eps)
    sg = np.abs(mug2) / np.sqrt(sigg2**2 + eps)
    out = np.empty(len(pred), dtype=np.float64)
    m2 = np.isin(pred, (0, 3)); out[m2] = np.minimum(sc[m2], sg[m2])
    m_miss = pred == 2; out[m_miss] = np.minimum(sc[m_miss], sm[m_miss])
    m14 = np.isin(pred, (1, 4)); out[m14] = np.minimum(sc[m14], np.minimum(sm[m14], sw[m14]))
    return out


def _evaluate_policy_standalone(
    record_id: str,
    model_version: str,
    init_stats: dict,
    policy_cfg: dict,
    cost_matrix: np.ndarray,
    reassess_fn: Callable[[], dict] | None = None,
) -> dict:
    p_init = np.asarray(init_stats["P_r_mean"], dtype=np.float64)
    p_init_draws = np.asarray(init_stats["P_r_draws"], dtype=np.float64)
    pred0 = int(np.argmax(p_init))
    r_acc0 = float((p_init * cost_matrix[:, pred0]).sum())
    r_q90_0 = float(np.quantile((p_init_draws * cost_matrix[None, :, pred0]).sum(axis=1), 0.90))
    h_r0 = float(init_stats["H_r"])
    u_epi0 = float(init_stats["U_epi_r"])
    snr_q10 = float(init_stats["snr_q10"])
    d_js = float(init_stats["d_js_mean"])
    dg1 = float(init_stats["delta_g1_mean"])
    d_phys_q90 = init_stats.get("d_phys_q90")
    d_wave_q90 = init_stats.get("d_wave_q90")

    warnings = []
    if d_wave_q90 is not None and float(d_wave_q90) > 60.0:
        warnings.append("WAVEFORM_FEATURE_SHIFT_INFO_ONLY")
    if d_phys_q90 is not None and float(d_phys_q90) > 15.0:
        warnings.append("PHYSICS_FEATURE_SHIFT_INFO_ONLY")
    if d_js > policy_cfg["tau_js"] or dg1 > policy_cfg["tau_dg1"]:
        warnings.append("CROSS_BRANCH_DISAGREEMENT")
    if snr_q10 < policy_cfg["tau_snr_q10"]:
        warnings.append("LOW_LOGIT_MARGIN_SNR")
    if r_q90_0 > policy_cfg["tau_risk_accept"]:
        warnings.append("HIGH_EXPECTED_MISCLASSIFICATION_RISK")

    triggered_rules = []
    tau_accept = float(policy_cfg["tau_risk_accept"])
    tau_esc = float(policy_cfg["tau_risk_escalate"])
    need_reassess = False
    direct_review = r_q90_0 > tau_esc and h_r0 > 0.85

    if direct_review:
        triggered_rules.append("R1_UNRESOLVABLE_SEVERE_RISK_AND_ENTROPY")
    else:
        if r_q90_0 > tau_accept:
            need_reassess = True
            triggered_rules.append("R2A_RISK_Q90_EXCEEDS_C_REVIEW")
        if snr_q10 < policy_cfg["tau_snr_q10"] and r_q90_0 > 0.35:
            need_reassess = True
            triggered_rules.append("R2B_LOW_MARGIN_SNR_Q10")
        if d_js > policy_cfg["tau_js"] or dg1 > policy_cfg["tau_dg1"]:
            need_reassess = True
            triggered_rules.append("R2C_BRANCH_DISAGREEMENT")
        if h_r0 > policy_cfg["tau_hr_accept"]:
            need_reassess = True
            triggered_rules.append("R2D_HIGH_RECORD_ENTROPY")

    base_ev = {
        "d_js_mean": round(d_js, 5),
        "delta_g1_mean": round(dg1, 5),
        "d_phys_q90_info": None if d_phys_q90 is None else round(float(d_phys_q90), 3),
        "d_wave_q90_info": None if d_wave_q90 is None else round(float(d_wave_q90), 3),
        "raw_shift_gating": False,
    }
    base_init = {
        "initial_prediction": CLASS_ORDER[pred0],
        "initial_probabilities": {CLASS_ORDER[i]: round(float(p_init[i]), 6) for i in range(5)},
        "initial_uncertainty": {"H_r": round(h_r0, 5), "U_epi_r": round(u_epi0, 6), "snr_q10": round(snr_q10, 4)},
        "initial_risk": {"R_acc": round(r_acc0, 4), "R_acc_q90": round(r_q90_0, 4)},
    }

    if not direct_review and not need_reassess:
        triggered_rules.append("R0_LOW_RISK_CONSISTENT_ACCEPT")
        return {
            "record_id": record_id, "model_version": model_version, **base_init,
            "selected_action": "ACCEPT", "triggered_rules": triggered_rules, "warnings": warnings,
            "reassessment_tool": None, "reassessment_executed": False, "reassessment_result": None,
            "final_prediction": CLASS_ORDER[pred0], "final_probabilities": base_init["initial_probabilities"],
            "final_uncertainty": base_init["initial_uncertainty"], "final_risk": base_init["initial_risk"],
            "final_action": "ACCEPT", "evidence": base_ev,
        }

    if direct_review or reassess_fn is None:
        return {
            "record_id": record_id, "model_version": model_version, **base_init,
            "selected_action": "HUMAN_REVIEW" if direct_review else "REASSESS",
            "triggered_rules": triggered_rules, "warnings": warnings + ["ESCALATED_TO_HUMAN_REVIEW"],
            "reassessment_tool": None if direct_review else "phys_16rev_plus_8rev_icc_logodds",
            "reassessment_executed": False, "reassessment_result": None,
            "final_prediction": CLASS_ORDER[pred0], "final_probabilities": base_init["initial_probabilities"],
            "final_uncertainty": base_init["initial_uncertainty"], "final_risk": base_init["initial_risk"],
            "final_action": "HUMAN_REVIEW", "evidence": base_ev,
        }

    ra = reassess_fn()
    p_fin = np.asarray(ra["P_r_mean"], dtype=np.float64)
    p_fin_draws = np.asarray(ra["P_r_draws"], dtype=np.float64)
    pred_f = int(np.argmax(p_fin))
    r_acc_f = float((p_fin * cost_matrix[:, pred_f]).sum())
    r_q90_f = float(np.quantile((p_fin_draws * cost_matrix[None, :, pred_f]).sum(axis=1), 0.90))
    h_fin = float(ra["H_r"])
    u_fin = float(ra["U_epi_r"])

    if r_q90_f <= tau_accept and h_fin <= 0.65:
        fin_act = "ACCEPT"
        triggered_rules.append("R3_REASSESS_RESOLVED_TO_ACCEPT")
    else:
        fin_act = "HUMAN_REVIEW"
        triggered_rules.append("R3_REASSESS_STILL_UNCERTAIN_HUMAN_REVIEW")
        warnings.append("ESCALATED_AFTER_REASSESSMENT")

    ra_res = {
        "predicted_class": CLASS_ORDER[pred_f],
        "probabilities": {CLASS_ORDER[i]: round(float(p_fin[i]), 6) for i in range(5)},
        "H_r": round(h_fin, 5), "U_epi_r": round(u_fin, 6),
        "R_acc": round(r_acc_f, 4), "R_acc_q90": round(r_q90_f, 4),
    }
    return {
        "record_id": record_id, "model_version": model_version, **base_init,
        "selected_action": "REASSESS", "triggered_rules": triggered_rules, "warnings": warnings,
        "reassessment_tool": "phys_16rev_plus_8rev_icc_logodds", "reassessment_executed": True, "reassessment_result": ra_res,
        "final_prediction": CLASS_ORDER[pred_f], "final_probabilities": ra_res["probabilities"],
        "final_uncertainty": {"H_r": round(h_fin, 5), "U_epi_r": round(u_fin, 6), "snr_q10": round(snr_q10, 4)},
        "final_risk": {"R_acc": round(r_acc_f, 4), "R_acc_q90": round(r_q90_f, 4)},
        "final_action": fin_act, "evidence": base_ev,
    }


class WindGearDiagnosticEngine:
    """Self-contained runtime inference engine loading exclusively from `model_bundle/`."""

    def __init__(self, bundle_dir: str | Path, device: str = "auto") -> None:
        self.bundle_dir = Path(bundle_dir).resolve()
        if not self.bundle_dir.exists():
            raise FileNotFoundError(f"Model bundle directory does not exist: {self.bundle_dir}")

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model_cfg = json.loads((self.bundle_dir / "model_config.json").read_text(encoding="utf-8"))
        self.cal_cfg = json.loads((self.bundle_dir / "calibration.json").read_text(encoding="utf-8"))
        self.policy_cfg = json.loads((self.bundle_dir / "policy_config.json").read_text(encoding="utf-8"))
        self.cost_matrix = np.asarray(self.policy_cfg["COST_matrix"], dtype=np.float64)

        # Load frozen CAResNet backbone & GAP+GMP binary head strictly in eval()
        ckpt_dir = self.bundle_dir / "checkpoints"
        self.backbone = build_model("caresnet", in_channels=1, num_classes=5, length=4096).to(self.device)
        obj_w = torch.load(ckpt_dir / "W_full.pt", map_location=self.device, weights_only=False)
        sd_w = obj_w["state_dict"] if isinstance(obj_w, dict) and "state_dict" in obj_w else obj_w
        self.backbone.load_state_dict(sd_w, strict=True)
        self.backbone.eval()

        self.head_g2 = _GAPGMPHead().to(self.device)
        obj_h = torch.load(ckpt_dir / "gapgmp_full.pt", map_location=self.device, weights_only=False)
        sd_h = obj_h["head"] if isinstance(obj_h, dict) and "head" in obj_h else obj_h
        self.head_g2.load_state_dict(sd_h, strict=True)
        self.head_g2.eval()

        self.idx_all60 = np.arange(60, dtype=np.int64)
        self.idx_order48 = np.asarray([PCOLS_60.index(c) for c in ORDER48_COLS], dtype=np.int64)

        self.phys8 = self._load_phys_npz(self.bundle_dir / "physics_unified.npz")
        self.phys16 = self._load_phys_npz(self.bundle_dir / "reassess_16rev.npz")

        shift_npz = np.load(self.bundle_dir / "shift_detectors.npz", allow_pickle=False)
        self.shift_info = {k: shift_npz[k] for k in shift_npz.files}

    @staticmethod
    def _load_phys_npz(path: Path) -> dict[str, dict[str, Any]]:
        z = np.load(path, allow_pickle=False)
        out = {}
        for node in ("c", "m", "w"):
            out[node] = {
                "theta": z[f"{node}_theta"],
                "cov": z[f"{node}_cov"],
                "fac": z[f"{node}_fac"],
                "scaler_mean": z[f"{node}_scaler_mean"],
                "scaler_scale": z[f"{node}_scaler_scale"],
                "speedproj_mode": str(z[f"{node}_sp_mode"]),
                "speed_mean": float(z[f"{node}_sp_mean"]),
                "beta_spd": z[f"{node}_sp_beta"],
            }
        return out

    @torch.no_grad()
    def _run_waveform_and_locked_mc(
        self,
        windows: np.ndarray,
        m_samples: int,
        seed: int,
        progress_cb: Callable[[dict], None] | None = None,
    ) -> dict[str, np.ndarray]:
        self.backbone.eval()
        self.head_g2.eval()
        n = len(windows)
        pooled_list, w5_logits_list = [], []
        bs = 512
        for i0 in range(0, n, bs):
            xb = torch.from_numpy(windows[i0 : i0 + bs]).to(self.device)
            fmap = self.backbone.forward_feature_map(xb)
            w5_l = self.backbone.fc(fmap.flatten(1))
            pool = torch.cat([fmap.mean(-1), fmap.amax(-1)], dim=1)
            pooled_list.append(pool.float())
            w5_logits_list.append(w5_l.float().cpu().numpy())
            if progress_cb:
                progress_cb({"stage": "waveform_progress", "done_windows": min(i0 + bs, n), "total_windows": n})

        pooled = torch.cat(pooled_list, dim=0)  # [N, 384] on self.device
        w5_l = np.concatenate(w5_logits_list, axis=0)
        w5_l -= w5_l.max(axis=1, keepdims=True)
        w5_p = np.exp(w5_l) / np.exp(w5_l).sum(axis=1, keepdims=True)

        # Head-only coherent locked MC Dropout (LayerNorm strictly eval)
        ln, drop, fc = self.head_g2.classifier[0], self.head_g2.classifier[1], self.head_g2.classifier[2]
        assert not ln.training
        p_drop = float(drop.p)
        scale = 1.0 / max(1.0 - p_drop, 1e-12)
        normed = ln(pooled)
        det_logits = fc(normed).float().cpu().numpy()
        zd = det_logits - det_logits.max(axis=1, keepdims=True)
        qd = np.clip(np.exp(zd) / np.exp(zd).sum(axis=1, keepdims=True), 1e-12, 1.0)
        qd /= qd.sum(axis=1, keepdims=True)
        dz_det = logit(qd[:, 1])

        gen = torch.Generator(device="cpu").manual_seed(seed)
        masks = ((torch.rand((m_samples, normed.shape[1]), generator=gen) >= p_drop).to(normed.dtype) * scale).to(self.device)
        logits_m = np.zeros((m_samples, n, 2), dtype=np.float64)
        for m in range(m_samples):
            logits_m[m] = fc(normed * masks[m : m + 1]).float().cpu().numpy()

        zm = logits_m - logits_m.max(axis=2, keepdims=True)
        qm = np.clip(np.exp(zm) / np.exp(zm).sum(axis=2, keepdims=True), 1e-12, 1.0)
        qm /= qm.sum(axis=2, keepdims=True)
        dz_m = logit(qm[:, :, 1])
        return {
            "pooled_np": pooled.cpu().numpy(),
            "w5_probs": w5_p,
            "dz_det": dz_det,
            "dz_samples": dz_m,
            "sigma_z_g2": dz_m.std(axis=0),
        }

    def _mahalanobis_info(self, x: np.ndarray, prefix: str) -> np.ndarray:
        xs = (x - self.shift_info[f"{prefix}_scale_mean"]) / self.shift_info[f"{prefix}_scale_std"]
        prec = self.shift_info[f"{prefix}_prec"]
        mus = self.shift_info[f"{prefix}_mus"]  # [5, D]
        dists = []
        for c in range(mus.shape[0]):
            diff = xs - mus[c : c + 1]
            d2 = np.einsum("ni,ij,nj->n", diff, prec, diff)
            dists.append(np.sqrt(np.clip(d2, 0.0, None)))
        return np.min(np.stack(dists, axis=1), axis=1)

    def _run_core(
        self,
        raw_2ch: np.ndarray,
        meta: dict[str, Any],
        recording_id: str,
        m_samples: int = 128,
        seed: int = 0,
        max_workers: int = 8,
        precomputed_phys8: np.ndarray | None = None,
        progress_cb: Callable[[dict], None] | None = None,
    ) -> InferenceReport:
        t_all0 = time.perf_counter()
        run_id = str(uuid.uuid4())[:12]
        speed_hz = float(meta["rotational_speed_hz"])
        fs = int(meta["sample_rate_hz"])

        # 1) Window extraction
        t_w0 = time.perf_counter()
        windows, win_starts = extract_waveform_windows(raw_2ch[:, 0])
        t_win = time.perf_counter() - t_w0
        n_win = len(windows)
        if progress_cb:
            progress_cb({"stage": "windowing", "n_windows": n_win, "duration_sec": meta["duration_sec"]})

        # 2) 8-rev Physics Extraction (or verified precomputed array only when reproducing baseline checks)
        t_p0 = time.perf_counter()
        if precomputed_phys8 is not None:
            phys8 = np.asarray(precomputed_phys8, dtype=np.float32)
        else:
            phys8 = extract_centered_8rev_physics(
                raw_2ch, win_starts, speed_hz, fs, max_workers=max_workers,
                progress_cb=(lambda d, t: progress_cb({"stage": "physics_progress", "done_windows": d, "total_windows": t})) if progress_cb else None,
            )
        t_phys8 = time.perf_counter() - t_p0

        # 3) Waveform backbone + Locked MC Dropout
        t_wf0 = time.perf_counter()
        wf = self._run_waveform_and_locked_mc(windows, m_samples=m_samples, seed=seed, progress_cb=progress_cb)
        t_wf = time.perf_counter() - t_wf0

        # 4) Physics posterior sampling & exact draw-by-draw calibrated fusion
        t_u0 = time.perf_counter()
        xc = _node_design_matrix(phys8, speed_hz, self.phys8["c"], self.idx_all60)
        xm = _node_design_matrix(phys8, speed_hz, self.phys8["m"], self.idx_order48)
        xw = _node_design_matrix(phys8, speed_hz, self.phys8["w"], self.idx_order48)

        muc, sigc, zc_m = _sample_antithetic(xc, self.phys8["c"]["theta"], self.phys8["c"]["cov"], self.phys8["c"]["fac"], m_samples, seed + 1)
        mum, sigm, zm_m = _sample_antithetic(xm, self.phys8["m"]["theta"], self.phys8["m"]["cov"], self.phys8["m"]["fac"], m_samples, seed + 2)
        muw, sigw, zw_m = _sample_antithetic(xw, self.phys8["w"]["theta"], self.phys8["w"]["cov"], self.phys8["w"]["fac"], m_samples, seed + 3)

        cal8 = self.cal_cfg["node_wise_no_bias_8rev"]
        p_m = _fuse_from_node_logits(
            zc_m / cal8["T_coarse"],
            zm_m / cal8["T_miss"],
            zw_m / cal8["T_wb"],
            wf["dz_samples"] / cal8["T_g2"],
        )
        p_mean = np.clip(p_m.mean(axis=0), 1e-12, 1.0)
        p_mean /= p_mean.sum(axis=1, keepdims=True)
        h_win = -(p_mean * np.log(p_mean)).sum(axis=1)
        h_cond_win = -(p_m * np.log(p_m)).sum(axis=2).mean(axis=0)
        u_epi_win = np.clip(h_win - h_cond_win, 0.0, None)
        sig_z_win = np.sqrt(
            p_mean[:, [1, 2, 4]].sum(axis=1) * (sigc / cal8["T_coarse"]) ** 2
            + (p_mean[:, 1] + p_mean[:, 4]) * (sigw / cal8["T_wb"]) ** 2
            + p_mean[:, [0, 3]].sum(axis=1) * (wf["sigma_z_g2"] / cal8["T_g2"]) ** 2
        )
        snr_z_win = _compute_snr_z(
            p_mean,
            muc / cal8["T_coarse"], sigc / cal8["T_coarse"],
            mum / cal8["T_miss"], sigm / cal8["T_miss"],
            muw / cal8["T_wb"], sigw / cal8["T_wb"],
            wf["dz_det"] / cal8["T_g2"], wf["sigma_z_g2"] / cal8["T_g2"],
        )

        # Branch disagreement vs frozen W5 CAResNet + informational Mahalanobis diagnostics
        d_js = _js_div(p_mean, wf["w5_probs"])
        dg1 = np.abs(p_mean[:, [1, 2, 4]].sum(axis=1) - wf["w5_probs"][:, [1, 2, 4]].sum(axis=1))
        d_phys = self._mahalanobis_info(np.log1p(phys8.astype(np.float64)), "phys")
        d_wave = self._mahalanobis_info(wf["pooled_np"].astype(np.float64), "wave")

        # Recording-level tail_risk_aware & risk computation
        win_risks = (p_mean @ self.cost_matrix).min(axis=1)
        tail_mask = win_risks >= np.quantile(win_risks, 0.80)
        pr_m = np.clip(0.80 * p_m.mean(axis=1) + 0.20 * p_m[:, tail_mask, :].mean(axis=1), 1e-12, 1.0)
        pr_m /= pr_m.sum(axis=-1, keepdims=True)
        pr_mean = pr_m.mean(axis=0); pr_mean /= pr_mean.sum()
        pred0 = int(np.argmax(pr_mean))
        h_r0 = float(-(pr_mean * np.log(pr_mean)).sum())
        h_r0_cond = float(-(pr_m * np.log(pr_m)).sum(axis=1).mean())
        u_epi_r0 = float(max(0.0, h_r0 - h_r0_cond))
        r_acc0 = float((pr_mean * self.cost_matrix[:, pred0]).sum())
        r_q90_0 = float(np.quantile((pr_m * self.cost_matrix[None, :, pred0]).sum(axis=1), 0.90))
        t_unc = time.perf_counter() - t_u0

        if progress_cb:
            progress_cb({"stage": "uncertainty_fusion", "initial_prediction": CLASS_ORDER[pred0], "H_r": h_r0, "R_acc_q90": r_q90_0})

        # 5) Operational Diagnostic Policy + Live 16-rev Reassessment on Trigger
        t_r0 = time.perf_counter()
        init_stats = {
            "P_r_mean": pr_mean, "P_r_draws": pr_m,
            "H_r": h_r0, "U_epi_r": u_epi_r0,
            "snr_q10": float(np.quantile(snr_z_win, 0.10)),
            "d_js_mean": float(d_js.mean()), "delta_g1_mean": float(dg1.mean()),
            "d_phys_q90": float(np.quantile(d_phys, 0.90)),
            "d_wave_q90": float(np.quantile(d_wave, 0.90)),
        }

        def _live_reassess_16rev() -> dict:
            if progress_cb:
                progress_cb({"stage": "reassessment", "tool": "phys_16rev_plus_8rev_icc_logodds"})
            phys16 = extract_16rev_reassess_physics(raw_2ch, speed_hz, fs, segments=24)
            xc16 = _node_design_matrix(phys16, speed_hz, self.phys16["c"], self.idx_all60)
            xm16 = _node_design_matrix(phys16, speed_hz, self.phys16["m"], self.idx_order48)
            xw16 = _node_design_matrix(phys16, speed_hz, self.phys16["w"], self.idx_order48)
            _, _, zc16 = _sample_antithetic(xc16, self.phys16["c"]["theta"], self.phys16["c"]["cov"], self.phys16["c"]["fac"], m_samples, seed + 101)
            _, _, zm16 = _sample_antithetic(xm16, self.phys16["m"]["theta"], self.phys16["m"]["cov"], self.phys16["m"]["fac"], m_samples, seed + 102)
            _, _, zw16 = _sample_antithetic(xw16, self.phys16["w"]["theta"], self.phys16["w"]["cov"], self.phys16["w"]["fac"], m_samples, seed + 103)
            cal16 = self.cal_cfg["node_wise_no_bias_16rev"]
            zc_c = 0.5 * (zc_m.mean(axis=1) / cal8["T_coarse"] + zc16.mean(axis=1) / cal16["T_coarse"])
            zm_c = 0.5 * (zm_m.mean(axis=1) / cal8["T_miss"] + zm16.mean(axis=1) / cal16["T_miss"])
            zw_c = 0.5 * (zw_m.mean(axis=1) / cal8["T_wb"] + zw16.mean(axis=1) / cal16["T_wb"])
            zg2_c = wf["dz_samples"].mean(axis=1) / cal8["T_g2"]
            pc_draws = _fuse_from_node_logits(zc_c, zm_c, zw_c, zg2_c)
            pc_mean = pc_draws.mean(axis=0); pc_mean /= pc_mean.sum()
            hc_tot = float(-(pc_mean * np.log(pc_mean)).sum())
            hc_con = float(-(pc_draws * np.log(pc_draws)).sum(axis=1).mean())
            return {"P_r_mean": pc_mean, "P_r_draws": pc_draws, "H_r": hc_tot, "U_epi_r": float(max(0.0, hc_tot - hc_con))}

        dec = _evaluate_policy_standalone(recording_id, f"{MODEL_ID}:{MODEL_VERSION}", init_stats, self.policy_cfg, self.cost_matrix, reassess_fn=_live_reassess_16rev)
        t_reassess = time.perf_counter() - t_r0 if dec["reassessment_executed"] else 0.0
        t_total = time.perf_counter() - t_all0

        fin_probs = dec["final_probabilities"]
        fin_unc = dec["final_uncertainty"]
        fin_risk = dec["final_risk"]

        # Compact per-window summary + downsampled time series for smooth frontend curves
        pred_win = p_mean.argmax(axis=1)
        rep = InferenceReport(
            schema_version=SCHEMA_VERSION,
            run_id=run_id,
            model_id=MODEL_ID,
            model_version=MODEL_VERSION,
            input_metadata={**meta, "recording_id": recording_id},
            window_predictions={
                "n_windows": n_win,
                "window_length": 4096,
                "window_stride": 2048,
                "window_starts": win_starts.tolist(),
                "predicted_class_indices": pred_win.tolist(),
                "probs": np.round(p_mean, 5).tolist(),
            },
            record_probabilities=fin_probs,
            predicted_class=dec["final_prediction"],
            predictive_uncertainty={
                "record_entropy_H_r": fin_unc["H_r"],
                "window_entropy_mean": round(float(h_win.mean()), 5),
                "window_entropy_q90": round(float(np.quantile(h_win, 0.90)), 5),
                "window_entropy_series": np.round(h_win, 5).tolist(),
                "aleatoric_conditional_entropy_null": None,
            },
            parameter_uncertainty={
                "record_epistemic_mi_U_epi_r": fin_unc["U_epi_r"],
                "window_epistemic_mi_mean": round(float(u_epi_win.mean()), 6),
                "window_epistemic_mi_series": np.round(u_epi_win, 6).tolist(),
                "window_snr_z_q10": fin_unc["snr_q10"],
                "window_snr_z_series": np.round(snr_z_win, 4).tolist(),
                "window_sigma_z_mean": round(float(sig_z_win.mean()), 5),
                "mc_and_param_draws_M": int(m_samples),
                "calibrated_posterior_type": "Hybrid_CR1_FPNull_alpha0_10_plus_Locked_MCDropout",
            },
            branch_disagreement={
                "d_js_mean": dec["evidence"]["d_js_mean"],
                "delta_g1_mean": dec["evidence"]["delta_g1_mean"],
                "d_phys_mahalanobis_q90_info": dec["evidence"]["d_phys_q90_info"],
                "d_wave_mahalanobis_q90_info": dec["evidence"]["d_wave_q90_info"],
            },
            record_risk={
                "expected_cost_R_acc": fin_risk["R_acc"],
                "epistemic_q90_cost_R_acc_q90": fin_risk["R_acc_q90"],
                "cost_review_threshold": float(self.policy_cfg["C_REVIEW"]),
                "cost_reassess_assumed": float(self.policy_cfg["C_REASSESS"]),
            },
            warnings=dec["warnings"],
            agent_action=dec["final_action"],
            decision_evidence={
                "initial_prediction": dec["initial_prediction"],
                "initial_probabilities": dec["initial_probabilities"],
                "initial_uncertainty": dec["initial_uncertainty"],
                "initial_risk": dec["initial_risk"],
                "selected_action": dec["selected_action"],
                "triggered_rules": dec["triggered_rules"],
                "reassessment_tool": dec["reassessment_tool"],
                "reassessment_executed": dec["reassessment_executed"],
                "reassessment_result": dec["reassessment_result"],
                "final_prediction": dec["final_prediction"],
                "final_action": dec["final_action"],
            },
            processing_time={
                "windowing_sec": round(t_win, 4),
                "physics_8rev_sec": round(t_phys8, 4),
                "waveform_mc_sec": round(t_wf, 4),
                "uncertainty_fusion_sec": round(t_unc, 4),
                "reassessment_sec": round(t_reassess, 4),
                "total_sec": round(t_total, 4),
            },
            limitations=[
                "Requires 2-channel planetary vibration + user-provided rotational speed (raw tachometer decoding is unsupported / null).",
                "Kinematics & filter bands are calibrated to WT-Planetary (48 kHz, fault_order=3.125, carrier_order=0.21875).",
                "COST matrix, C_REVIEW=1.5, and C_REASSESS=0.25 represent assumed engineering costs rather than field repair invoices.",
                "Single-rig BJUT model; treat Condition-2 cross-rig shift warnings as telemetry.",
            ],
        )
        if progress_cb:
            progress_cb({"stage": "completed", "final_prediction": rep.predicted_class, "agent_action": rep.agent_action, "total_sec": rep.processing_time["total_sec"]})
        return rep

    def diagnose_file(
        self,
        file_path: str | Path,
        speed_hz: float,
        sample_rate: int | None = None,
        channel_map: tuple[int, int] | list[int] | None = None,
        m_samples: int = 128,
        seed: int = 0,
        max_workers: int = 8,
        progress_cb: Callable[[dict], None] | None = None,
    ) -> InferenceReport:
        if progress_cb:
            progress_cb({"stage": "loading", "source": str(file_path)})
        raw_2ch, meta = load_raw_signal_and_metadata(file_path, sample_rate=sample_rate, speed_hz=speed_hz, channel_map=channel_map)
        return self._run_core(raw_2ch, meta, Path(file_path).name, m_samples=m_samples, seed=seed, max_workers=max_workers, progress_cb=progress_cb)

    def diagnose_array(
        self,
        signal_2ch: np.ndarray,
        sample_rate: int,
        speed_hz: float,
        recording_id: str = "in_memory_record",
        m_samples: int = 128,
        seed: int = 0,
        max_workers: int = 4,
        precomputed_phys8: np.ndarray | None = None,
        progress_cb: Callable[[dict], None] | None = None,
    ) -> InferenceReport:
        if progress_cb:
            progress_cb({"stage": "loading", "source": recording_id})
        raw_2ch, meta = load_raw_signal_and_metadata(signal_2ch, sample_rate=sample_rate, speed_hz=speed_hz)
        return self._run_core(raw_2ch, meta, recording_id, m_samples=m_samples, seed=seed, max_workers=max_workers, precomputed_phys8=precomputed_phys8, progress_cb=progress_cb)
