"""Standalone Phase 4 WindGear Diagnostic Engine v2.0.0 (backward compatible with schema v1.0.0).

Consumes `phase4_targeted_repair/model_bundle_v2/` strictly without labels, splits, or historical caches.
Incorporates:
  - Scale-invariant `dimless58` Coarse Node C
  - Bounded `tanh` shrinkage WB SpeedProj (`delta_max=7.5`, `beta_shrink=0.5`)
  - Refitted Hybrid CR1 + Fixed-Prior Nullspace covariances + locked GAP+GMP MC Dropout
  - Repaired 16-rev reassessment + Policy v2 waveform/post-reassessment guardrails
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from scipy.special import expit, logit

P4_DIR = Path(__file__).resolve().parent
ROOT = P4_DIR.parent
P3_DIR = ROOT / "phase3_unified_diagnosis"
for p in (str(ROOT), str(P4_DIR), str(P3_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from inference_pkg.engine import _GAPGMPHead, _compute_snr_z, _fuse_from_node_logits, _js_div, _sample_antithetic  # noqa: E402
from inference_pkg.preprocessing import (  # noqa: E402
    extract_16rev_reassess_physics,
    extract_centered_8rev_physics,
    extract_waveform_windows,
    load_raw_signal_and_metadata,
)
from inference_pkg.schema import CLASS_ORDER, MODEL_ID, SCHEMA_VERSION, InferenceReport  # noqa: E402
from policy_v2 import evaluate_policy_v2_for_record  # noqa: E402
from repairs import extract_coarse_features_from_60  # noqa: E402
from windgear.models import build_model  # noqa: E402

MODEL_VERSION_V2 = "2.0.0"


def _node_design_matrix_v2(phys60: np.ndarray, speed_hz: float, node_params: dict) -> np.ndarray:
    u = extract_coarse_features_from_60(phys60, node_params["feature_mode"])
    xs = (u - node_params["scaler_mean"][None, :]) / node_params["scaler_scale"][None, :]
    sp_mode = node_params["speedproj_mode"]
    if sp_mode != "none":
        raw_d = float(speed_hz) - float(node_params["speed_mean"])
        dmax = float(node_params["sp_delta_max"])
        if sp_mode == "linear":
            delta = raw_d
        elif sp_mode == "clipped":
            delta = float(np.clip(raw_d, -dmax, dmax))
        elif sp_mode == "tanh":
            delta = float(dmax * np.tanh(raw_d / max(dmax, 1e-8)))
        else:
            raise ValueError(f"Unknown speedproj_mode: {sp_mode}")
        xs = xs - delta * node_params["beta_spd"][None, :]
    return np.concatenate([np.ones((len(xs), 1), dtype=np.float64), xs], axis=1)


class WindGearDiagnosticEngineV2:
    """Self-contained runtime inference engine v2.0.0 loading from `model_bundle_v2/`."""

    def __init__(self, bundle_dir: str | Path | None = None, device: str = "auto") -> None:
        self.bundle_dir = (P4_DIR / "model_bundle_v2" if bundle_dir is None else Path(bundle_dir)).resolve()
        if not self.bundle_dir.exists():
            raise FileNotFoundError(f"Model bundle v2 directory does not exist: {self.bundle_dir}")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else torch.device(device)
        self.model_cfg = json.loads((self.bundle_dir / "model_config_v2.json").read_text(encoding="utf-8"))
        self.cal_cfg = json.loads((self.bundle_dir / "calibration_v2.json").read_text(encoding="utf-8"))
        self.policy_cfg = json.loads((self.bundle_dir / "policy_config_v2.json").read_text(encoding="utf-8"))
        self.cost_matrix = np.asarray(self.policy_cfg["COST_matrix"], dtype=np.float64)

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

        self.phys8 = self._load_phys_v2_npz(self.bundle_dir / "physics_v2.npz")
        self.phys16 = self._load_phys_v2_npz(self.bundle_dir / "reassess_16rev_v2.npz")
        shift_npz = np.load(self.bundle_dir / "shift_detectors.npz", allow_pickle=False)
        self.shift_info = {k: shift_npz[k] for k in shift_npz.files}

    @staticmethod
    def _load_phys_v2_npz(path: Path) -> dict[str, dict[str, Any]]:
        z = np.load(path, allow_pickle=False)
        out = {}
        for node in ("c", "m", "w"):
            out[node] = {
                "feature_mode": str(z[f"{node}_feature_mode"]),
                "theta": z[f"{node}_theta"],
                "cov": z[f"{node}_cov"],
                "fac": z[f"{node}_fac"],
                "scaler_mean": z[f"{node}_scaler_mean"],
                "scaler_scale": z[f"{node}_scaler_scale"],
                "speedproj_mode": str(z[f"{node}_sp_mode"]),
                "speed_mean": float(z[f"{node}_sp_mean"]),
                "sp_delta_max": float(z[f"{node}_sp_delta_max"]),
                "sp_beta_shrink": float(z[f"{node}_sp_beta_shrink"]),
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

        pooled = torch.cat(pooled_list, dim=0)
        w5_l = np.concatenate(w5_logits_list, axis=0)
        w5_l -= w5_l.max(axis=1, keepdims=True)
        w5_p = np.exp(w5_l) / np.exp(w5_l).sum(axis=1, keepdims=True)

        ln, drop, fc = self.head_g2.classifier[0], self.head_g2.classifier[1], self.head_g2.classifier[2]
        assert not ln.training
        p_drop = float(drop.p)
        scale = 1.0 / max(1.0 - p_drop, 1e-12)
        normed = ln(pooled)
        det_logits = fc(normed).double().cpu().numpy()
        zd = det_logits - det_logits.max(axis=1, keepdims=True)
        qd = np.clip(np.exp(zd) / np.exp(zd).sum(axis=1, keepdims=True), 1e-12, 1.0 - 1e-12)
        qd /= qd.sum(axis=1, keepdims=True)
        dz_det = logit(qd[:, 1])

        gen = torch.Generator(device="cpu").manual_seed(seed)
        masks = ((torch.rand((m_samples, normed.shape[1]), generator=gen) >= p_drop).to(normed.dtype) * scale).to(self.device)
        logits_m = np.zeros((m_samples, n, 2), dtype=np.float64)
        for m in range(m_samples):
            logits_m[m] = fc(normed * masks[m : m + 1]).double().cpu().numpy()

        zm = logits_m - logits_m.max(axis=2, keepdims=True)
        qm = np.clip(np.exp(zm) / np.exp(zm).sum(axis=2, keepdims=True), 1e-12, 1.0 - 1e-12)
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
        mus = self.shift_info[f"{prefix}_mus"]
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

        t_w0 = time.perf_counter()
        windows, win_starts = extract_waveform_windows(raw_2ch[:, 0])
        t_win = time.perf_counter() - t_w0
        n_win = len(windows)
        if progress_cb:
            progress_cb({"stage": "windowing", "n_windows": n_win, "duration_sec": meta["duration_sec"]})

        t_p0 = time.perf_counter()
        if precomputed_phys8 is not None:
            phys8 = np.asarray(precomputed_phys8, dtype=np.float32)
        else:
            phys8 = extract_centered_8rev_physics(
                raw_2ch, win_starts, speed_hz, fs, max_workers=max_workers,
                progress_cb=(lambda d, t: progress_cb({"stage": "physics_progress", "done_windows": d, "total_windows": t})) if progress_cb else None,
            )
        t_phys8 = time.perf_counter() - t_p0

        t_wf0 = time.perf_counter()
        wf = self._run_waveform_and_locked_mc(windows, m_samples=m_samples, seed=seed, progress_cb=progress_cb)
        t_wf = time.perf_counter() - t_wf0

        t_u0 = time.perf_counter()
        xc = _node_design_matrix_v2(phys8, speed_hz, self.phys8["c"])
        xm = _node_design_matrix_v2(phys8, speed_hz, self.phys8["m"])
        xw = _node_design_matrix_v2(phys8, speed_hz, self.phys8["w"])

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

        d_js = _js_div(p_mean, wf["w5_probs"])
        dg1 = np.abs(p_mean[:, [1, 2, 4]].sum(axis=1) - wf["w5_probs"][:, [1, 2, 4]].sum(axis=1))
        d_phys = self._mahalanobis_info(np.log1p(phys8.astype(np.float64)), "phys")
        d_wave = self._mahalanobis_info(wf["pooled_np"].astype(np.float64), "wave")

        win_risks = (p_mean @ self.cost_matrix).min(axis=1)
        tail_mask = win_risks >= np.quantile(win_risks, 0.80)
        pr_m = np.clip(0.80 * p_m.mean(axis=1) + 0.20 * p_m[:, tail_mask, :].mean(axis=1), 1e-12, 1.0)
        pr_m /= pr_m.sum(axis=-1, keepdims=True)
        pr_mean = pr_m.mean(axis=0); pr_mean /= pr_mean.sum()
        pred0 = int(np.argmax(pr_mean))
        h_r0 = float(-(pr_mean * np.log(pr_mean)).sum())
        h_r0_cond = float(-(pr_m * np.log(pr_m)).sum(axis=1).mean())
        u_epi_r0 = float(max(0.0, h_r0 - h_r0_cond))
        r_q90_0 = float(np.quantile((pr_m * self.cost_matrix[None, :, pred0]).sum(axis=1), 0.90))
        t_unc = time.perf_counter() - t_u0

        if progress_cb:
            progress_cb({"stage": "uncertainty_fusion", "initial_prediction": CLASS_ORDER[pred0], "H_r": h_r0, "R_acc_q90": r_q90_0})

        t_r0 = time.perf_counter()
        init_stats = {
            "P_r_mean": pr_mean,
            "P_r_draws": pr_m,
            "H_r": h_r0,
            "U_epi_r": u_epi_r0,
            "snr_q10": float(np.quantile(snr_z_win, 0.10)),
            "d_js_mean": float(d_js.mean()),
            "delta_g1_mean": float(dg1.mean()),
            "P_w5_r_mean": wf["w5_probs"].mean(axis=0),
            "d_phys_q90": float(np.quantile(d_phys, 0.90)),
            "d_wave_q90": float(np.quantile(d_wave, 0.90)),
        }

        def _live_reassess_16rev() -> dict:
            if progress_cb:
                progress_cb({"stage": "reassessment", "tool": "phys_16rev_repaired_plus_8rev_icc"})
            phys16 = extract_16rev_reassess_physics(raw_2ch, speed_hz, fs, segments=24)
            xc16 = _node_design_matrix_v2(phys16, speed_hz, self.phys16["c"])
            xm16 = _node_design_matrix_v2(phys16, speed_hz, self.phys16["m"])
            xw16 = _node_design_matrix_v2(phys16, speed_hz, self.phys16["w"])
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

        dec = evaluate_policy_v2_for_record(recording_id, f"{MODEL_ID}:{MODEL_VERSION_V2}", init_stats, self.policy_cfg, reassess_fn=_live_reassess_16rev)
        t_reassess = time.perf_counter() - t_r0 if dec["reassessment_executed"] else 0.0
        t_total = time.perf_counter() - t_all0

        fin_probs = dec["final_probabilities"]
        fin_unc = dec["final_uncertainty"]
        fin_risk = dec["final_risk"]
        pred_win = p_mean.argmax(axis=1)
        speed_note = "high_speed_experimental (>35 Hz: repair-evaluated on 40-55 Hz, not untouched confirmatory holdout)" if speed_hz > 35.0 else "within_dev_speed_range (20-35 Hz)"

        rep = InferenceReport(
            schema_version=SCHEMA_VERSION,
            run_id=run_id,
            model_id=MODEL_ID,
            model_version=MODEL_VERSION_V2,
            input_metadata={**meta, "recording_id": recording_id, "speed_regime_status": speed_note},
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
                "calibrated_posterior_type": "Hybrid_CR1_FPNull_alpha0_10_plus_Locked_MCDropout_v2",
            },
            branch_disagreement={
                "d_js_mean": dec["evidence"]["d_js_mean"],
                "delta_g1_mean": dec["evidence"]["delta_g1_mean"],
                "g1_w5_mean": dec["evidence"]["g1_w5_mean"],
                "d_phys_mahalanobis_q90_info": dec["evidence"]["d_phys_q90_info"],
                "d_wave_mahalanobis_q90_info": dec["evidence"]["d_wave_q90_info"],
            },
            record_risk={
                "expected_cost_R_acc": fin_risk["R_acc"],
                "epistemic_q90_cost_R_acc_q90": fin_risk["R_acc_q90"],
                "cost_review_threshold": float(self.policy_cfg["C_REVIEW"]),
                "cost_reassess_assumed": float(self.policy_cfg["C_REASSESS"]),
            },
            warnings=dec["warnings"] + (["HIGH_SPEED_EXPERIMENTAL_REGIME"] if speed_hz > 35.0 else []),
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
                "Kinematics & filter bands are calibrated to WT-Planetary (48 kHz, fault_order=3.125, carrier_order=0.21875); cross-rig external datasets (e.g., MCC5-THU parallel-shaft 12.8 kHz) are physically incompatible without kinematics reparameterization.",
                "COST matrix, C_REVIEW=1.5, and C_REASSESS=0.25 represent assumed engineering costs rather than field repair invoices.",
                "Single-rig BJUT model: 20-35 Hz is within development speed bounds; 40-55 Hz is high_speed_experimental (post-inspection repair benchmark, not independent confirmatory holdout).",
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


def main() -> None:
    parser = argparse.ArgumentParser(description="WindGear Phase 4 Standalone Diagnostic Engine v2.0.0")
    parser.add_argument("--input", required=True, help="Path to raw vibration file (.mat/.npy/.npz/.csv)")
    parser.add_argument("--speed-hz", required=True, type=float, help="Rotational speed in Hz (>0)")
    parser.add_argument("--sample-rate", type=int, default=None, help="Override sampling rate in Hz")
    parser.add_argument("--bundle-dir", default=str(P4_DIR / "model_bundle_v2"), help="Path to model_bundle_v2 directory")
    parser.add_argument("--m-samples", type=int, default=128, help="Even MC+param draw count")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--output-json", default=None, help="Optional output JSON report path")
    args = parser.parse_args()

    engine = WindGearDiagnosticEngineV2(args.bundle_dir)
    rep = engine.diagnose_file(args.input, speed_hz=args.speed_hz, sample_rate=args.sample_rate, m_samples=args.m_samples, seed=args.seed)
    d = rep.to_dict()
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(d, indent=2), encoding="utf-8")
    summary = {k: d[k] for k in ("schema_version", "model_version", "predicted_class", "agent_action", "record_probabilities", "warnings", "processing_time")}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
