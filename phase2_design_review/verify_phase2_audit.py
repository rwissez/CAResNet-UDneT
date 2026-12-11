"""Lightweight read-only verification and statistical audit script for Phase 2 Design Review.

Reads frozen artifacts under `full_data_study/cache/`, `phase1_study/outputs/`,
and `full_data_study/outputs/` without launching any GPU training or modifying
any frozen files. Exports verified audit tables under `phase2_design_review/audit_tables/`.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

P2_DIR = Path(__file__).resolve().parent
ROOT = P2_DIR.parent
OUT_DIR = P2_DIR / "audit_tables"

for p in (str(ROOT), str(ROOT / "phase1_study")):
    if p not in sys.path:
        sys.path.insert(0, p)

from phase1_study.physics_models import (  # noqa: E402
    ORDER48_COLS,
    PCOLS,
    IDHierPhysModel,
    extract_log1p_x,
)
from windgear.models import build_model  # noqa: E402


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_file_inventory(meta: pd.DataFrame, sidx: dict) -> pd.DataFrame:
    """Audit all 40 MAT files, split disjointness, and physical overlap ratios."""
    all_valid_map = {k: np.asarray(v, dtype=np.int64) for k, v in sidx["all_valid"].items()}
    all_ids = np.concatenate(list(all_valid_map.values()))
    assert len(all_ids) == 287712, f"Expected 287712, got {len(all_ids)}"
    assert len(np.unique(all_ids)) == 287712, "Index overlap across splits!"

    split_files = {k: set(meta.iloc[v]["file"].unique()) for k, v in all_valid_map.items()}
    for a in split_files:
        for b in split_files:
            if a < b:
                inter = split_files[a] & split_files[b]
                assert not inter, f"File overlap between {a} and {b}: {inter}"

    rows = []
    for sp, idxs in all_valid_map.items():
        sub = meta.iloc[idxs]
        for fn, g in sub.groupby("file"):
            ws = np.sort(g["window_start"].to_numpy(dtype=np.int64))
            stride = int(np.median(np.diff(ws))) if len(ws) > 1 else 0
            spd = float(g["speed"].iloc[0])
            phys_len = int(np.ceil(8.0 * 48000.0 / spd))
            wave_ov = round(100.0 * (4096 - stride) / 4096.0, 2) if stride else 0.0
            phys_ov = round(100.0 * (phys_len - stride) / float(phys_len), 2) if stride else 0.0
            rows.append(
                {
                    "split": sp,
                    "file": fn,
                    "class": str(g["class"].iloc[0]),
                    "y_true": int(g["y_true"].iloc[0]),
                    "condition": int(g["condition"].iloc[0]),
                    "speed_hz": spd,
                    "n_win_all_valid": int(len(g)),
                    "window_start_min": int(ws[0]),
                    "window_start_max": int(ws[-1]),
                    "stride_samples": stride,
                    "waveform_overlap_pct": wave_ov,
                    "phys_context_samples": phys_len,
                    "phys_overlap_pct": phys_ov,
                }
            )
    df = pd.DataFrame(rows).sort_values(["split", "y_true", "speed_hz", "file"]).reset_index(drop=True)
    assert len(df) == 40
    df.to_csv(OUT_DIR / "file_inventory_40.csv", index=False)
    return df


def run_repro_check(frames: dict[str, pd.DataFrame]) -> dict:
    """Independently refit IDHierPhys (Cfixed & Cscaled) on all_valid and check exact match vs Phase 1."""
    sub_df = pd.read_csv(ROOT / "phase1_study/outputs/track_a1_subtasks.csv")
    with open(ROOT / "phase1_study/outputs/wb_reg_diagnostics.json", encoding="utf-8") as f:
        wb_diag_ref = {d["scale"]: d for d in json.load(f)}["all_valid"]

    src = frames["train"]
    spd_src = src["speed"].to_numpy(dtype=float)
    uniq_spds = sorted(np.unique(spd_src).tolist())

    models_out = {}
    repro_diffs = []
    for tag, scale_inv in (("A1_IDHier_Cfixed", False), ("A1_IDHier_Cscaled", True)):
        oof_g = np.zeros(len(src))
        oof_qw = np.zeros(len(src))
        for spd in uniq_spds:
            held = spd_src == spd
            mk = IDHierPhysModel(c_ref=0.1, scale_invariant=scale_inv).fit(src.loc[~held].reset_index(drop=True))
            rk = mk.predict(src.loc[held].reset_index(drop=True), cov_type="naive_laplace", m_samples=5, seed=0)
            oof_g[held] = rk["g1_map"]
            oof_qw[held] = rk["q_wb_map"]

        m_full = IDHierPhysModel(c_ref=0.1, scale_invariant=scale_inv).fit(src)
        models_out[tag] = m_full

        preds_sp = {"source_oof": (oof_g, oof_qw)}
        for sp in ("calib", "test", "test_ood"):
            r_sp = m_full.predict(frames[sp], cov_type="naive_laplace", m_samples=5, seed=0)
            preds_sp[sp] = (r_sp["g1_map"], r_sp["q_wb_map"])

        for sp, (g_hat, qw_hat) in preds_sp.items():
            fr_sp = frames["train" if sp == "source_oof" else sp]
            y = fr_sp["y_true"].to_numpy(dtype=int)
            z_true = np.isin(y, (1, 2, 4)).astype(int)
            coarse_acc = float(((g_hat >= 0.5).astype(int) == z_true).mean())
            m14 = np.isin(y, (1, 4))
            yb = (y[m14] == 4).astype(int)
            qw14 = qw_hat[m14]
            wb_auc = float(roc_auc_score(yb, qw14))
            wb_w = float((qw14[yb == 1] >= 0.5).mean())
            wb_b = float((qw14[yb == 0] < 0.5).mean())

            ref = sub_df[
                (sub_df["protocol"] == "native_scale")
                & (sub_df["scale"] == "all_valid")
                & (sub_df["model"] == tag)
                & (sub_df["split"] == sp)
            ].iloc[0]
            diffs = {
                "model": tag,
                "split": sp,
                "coarse_acc": {"repro": round(coarse_acc, 4), "phase1": float(ref["coarse_acc"]), "abs_diff": round(abs(coarse_acc - float(ref["coarse_acc"])), 6)},
                "wb_auc": {"repro": round(wb_auc, 4), "phase1": float(ref["wb_auc"]), "abs_diff": round(abs(wb_auc - float(ref["wb_auc"])), 6)},
                "wb_wear_rec": {"repro": round(wb_w, 4), "phase1": float(ref["wb_wear_rec"]), "abs_diff": round(abs(wb_w - float(ref["wb_wear_rec"])), 6)},
                "wb_broken_rec": {"repro": round(wb_b, 4), "phase1": float(ref["wb_broken_rec"]), "abs_diff": round(abs(wb_b - float(ref["wb_broken_rec"])), 6)},
            }
            for k in ("coarse_acc", "wb_auc", "wb_wear_rec", "wb_broken_rec"):
                assert diffs[k]["abs_diff"] <= 1e-4, f"Mismatch on {tag} {sp} {k}: {diffs[k]}"
            repro_diffs.append(diffs)

    # Verify parameter counts
    caresnet = build_model("caresnet", in_channels=1, num_classes=5, length=4096)
    h027 = _load_mod("h027_p2", ROOT / "027/waveform_heads.py")
    gap_head = h027.GAPGMPHead()
    tot_c = sum(p.numel() for p in caresnet.parameters())
    fc_c = sum(p.numel() for n, p in caresnet.named_parameters() if "fc" in n or "head" in n or "classifier" in n)
    tot_h = sum(p.numel() for p in gap_head.parameters())

    m_fx, m_sc = models_out["A1_IDHier_Cfixed"], models_out["A1_IDHier_Cscaled"]
    diag_check = {
        "Cfixed": {
            "n_train_wb": m_fx.wb.n_train,
            "c_used_wb": round(m_fx.wb.c_used, 6),
            "norm_w_wb": round(float(np.linalg.norm(m_fx.wb.theta_map[1:])), 4),
            "neff_coarse": round(m_fx.coarse.n_eff_icc, 2),
            "neff_wb": round(m_fx.wb.n_eff_icc, 2),
            "ref_wb_diag": wb_diag_ref["Cfixed"],
        },
        "Cscaled": {
            "n_train_wb": m_sc.wb.n_train,
            "c_used_wb": round(m_sc.wb.c_used, 6),
            "norm_w_wb": round(float(np.linalg.norm(m_sc.wb.theta_map[1:])), 4),
            "neff_coarse": round(m_sc.coarse.n_eff_icc, 2),
            "neff_wb": round(m_sc.wb.n_eff_icc, 2),
            "ref_wb_diag": wb_diag_ref["Cscaled"],
        },
        "param_counts": {
            "CAResNet_total": int(tot_c),
            "CAResNet_backbone": int(tot_c - fc_c),
            "CAResNet_flatten_head": int(fc_c),
            "GAPGMPHead_total": int(tot_h),
        },
        "subtask_repro": repro_diffs,
    }
    (OUT_DIR / "phase1_repro_check.json").write_text(json.dumps(diag_check, indent=2), encoding="utf-8")
    return {"model_sc": m_sc, "diag": diag_check}


def run_wb_shift_audit(frames: dict[str, pd.DataFrame], m_sc: IDHierPhysModel) -> None:
    """Export per-file WB logit drift and channel-band feature shift decomposition."""
    wb = m_sc.wb
    rows = []
    for sp in ("train", "calib", "test", "test_ood"):
        sub = frames[sp][frames[sp]["y_true"].isin((1, 4))].copy()
        xb = wb.design_matrix(sub)
        z = xb @ wb.theta_map
        y = (sub["y_true"] == 4).astype(int).to_numpy()
        auc = float(roc_auc_score(y, z))
        ts = np.linspace(z.min(), z.max(), 500)
        accs = [float(((z >= t) == y).mean()) for t in ts]
        bi = int(np.argmax(accs))
        rows.append(
            {
                "level": "split_summary",
                "split": sp,
                "file": "ALL",
                "y_true": -1,
                "speed_hz": -1.0,
                "n_win": int(len(sub)),
                "z_mean": round(float(z.mean()), 4),
                "z_std": round(float(z.std()), 4),
                "rec_at_0": round(float(((z >= 0.0) == y).mean()), 4),
                "split_auc": round(auc, 4),
                "oracle_z_thr": round(float(ts[bi]), 4),
                "oracle_max_acc": round(accs[bi], 4),
            }
        )
        for (fn, spd, yt), g in sub.groupby(["file", "speed", "y_true"]):
            zg = wb.design_matrix(g) @ wb.theta_map
            rec = float((zg >= 0.0).mean()) if int(yt) == 4 else float((zg < 0.0).mean())
            rows.append(
                {
                    "level": "file",
                    "split": sp,
                    "file": fn,
                    "y_true": int(yt),
                    "speed_hz": float(spd),
                    "n_win": int(len(g)),
                    "z_mean": round(float(zg.mean()), 4),
                    "z_std": round(float(zg.std()), 4),
                    "rec_at_0": round(rec, 4),
                    "split_auc": round(auc, 4),
                    "oracle_z_thr": np.nan,
                    "oracle_max_acc": np.nan,
                }
            )
    pd.DataFrame(rows).to_csv(OUT_DIR / "wb_shift_and_perfile.csv", index=False)

    w_wb = wb.theta_map[1:]
    x_w1 = wb.scaler.transform(extract_log1p_x(frames["train"][frames["train"]["y_true"] == 4], ORDER48_COLS))
    x_w2 = wb.scaler.transform(extract_log1p_x(frames["test_ood"][frames["test_ood"]["y_true"] == 4], ORDER48_COLS))
    x_b1 = wb.scaler.transform(extract_log1p_x(frames["train"][frames["train"]["y_true"] == 1], ORDER48_COLS))
    x_b2 = wb.scaler.transform(extract_log1p_x(frames["test_ood"][frames["test_ood"]["y_true"] == 1], ORDER48_COLS))
    dx_w = x_w2.mean(axis=0) - x_w1.mean(axis=0)
    dx_b = x_b2.mean(axis=0) - x_b1.mean(axis=0)
    dz_w = w_wb * dx_w
    dz_b = w_wb * dx_b

    feat_rows = []
    for i, col in enumerate(ORDER48_COLS):
        feat_rows.append(
            {
                "kind": "feature",
                "name": col,
                "w_wb": round(float(w_wb[i]), 4),
                "dx_W1_to_W2ood": round(float(dx_w[i]), 4),
                "dx_B1_to_B2ood": round(float(dx_b[i]), 4),
                "dz_W1_to_W2ood": round(float(dz_w[i]), 4),
                "dz_B1_to_B2ood": round(float(dz_b[i]), 4),
            }
        )
    for prefix in ("ch0_band1", "ch0_band2", "ch0_band3", "ch1_band1", "ch1_band2", "ch1_band3"):
        m = np.array([c.startswith(prefix) for c in ORDER48_COLS])
        feat_rows.append(
            {
                "kind": "band_sum",
                "name": prefix,
                "w_wb": round(float(np.linalg.norm(w_wb[m])), 4),
                "dx_W1_to_W2ood": round(float(dx_w[m].mean()), 4),
                "dx_B1_to_B2ood": round(float(dx_b[m].mean()), 4),
                "dz_W1_to_W2ood": round(float(dz_w[m].sum()), 4),
                "dz_B1_to_B2ood": round(float(dz_b[m].sum()), 4),
            }
        )
    pd.DataFrame(feat_rows).to_csv(OUT_DIR / "wb_feature_band_drift.csv", index=False)


def run_covariance_audit(frames: dict[str, pd.DataFrame], m_sc: IDHierPhysModel) -> None:
    """Audit ranks, eigenvalues, centering bias, and Hybrid CR1 + FP-Neff nullspace covariance."""
    rows = []
    specs = [
        ("coarse", m_sc.coarse, frames["train"], frames["train"]["y_true"].isin((1, 2, 4)).astype(int).to_numpy()),
        (
            "missing",
            m_sc.missing,
            frames["train"][frames["train"]["y_true"].isin((1, 2, 4))].reset_index(drop=True),
            (frames["train"].loc[frames["train"]["y_true"].isin((1, 2, 4)), "y_true"] == 2).astype(int).to_numpy(),
        ),
        (
            "wb",
            m_sc.wb,
            frames["train"][frames["train"]["y_true"].isin((1, 4))].reset_index(drop=True),
            (frames["train"].loc[frames["train"]["y_true"].isin((1, 4)), "y_true"] == 4).astype(int).to_numpy(),
        ),
    ]
    for tname, mod, sub_tr, y_tr in specs:
        xb_tr = mod.design_matrix(sub_tr)
        f_tr = sub_tr["file"].to_numpy()
        p_hat = expit(xb_tr @ mod.theta_map)
        if mod.balanced:
            cls, cnts = np.unique(y_tr, return_counts=True)
            wmap = {int(c): len(y_tr) / (len(cls) * float(cnt)) for c, cnt in zip(cls, cnts)}
            sw = np.asarray([wmap[int(v)] for v in y_tr], dtype=np.float64)
        else:
            sw = np.ones(len(y_tr), dtype=np.float64)

        w_diag = sw * p_hat * (1.0 - p_hat)
        fisher_full = (xb_tr * np.sqrt(w_diag)[:, None]).T @ (xb_tr * np.sqrt(w_diag)[:, None])
        d_aug = xb_tr.shape[1]

        # Fixed-prior tempered Neff-Laplace (alpha_0 = 10.0, likelihood tempered by N_eff / N)
        h_fp = (mod.n_eff_icc / mod.n_train) * fisher_full + np.diag([1e-4] + [10.0] * (d_aug - 1))
        cf_fp = cho_factor(0.5 * (h_fp + h_fp.T), lower=True)
        cov_fp = 0.5 * (cho_solve(cf_fp, np.eye(d_aug)) + cho_solve(cf_fp, np.eye(d_aug)).T)

        # Centered vs uncentered CR1
        scores = xb_tr * (sw * (y_tr - p_hat))[:, None]
        g_mat = np.stack([scores[f_tr == fn].sum(axis=0) for fn in pd.unique(f_tr)], axis=0)
        g_cen = g_mat - g_mat.mean(axis=0, keepdims=True)
        h_inv = mod.covs["naive_laplace"]
        cr1_mult = float(mod.n_clusters) / float(mod.n_clusters - 1)
        cov_cr1 = mod.covs["cluster_cr1"]
        cov_cr1_cen = cr1_mult * (h_inv @ (g_cen.T @ g_cen) @ h_inv)
        cov_cr1_cen = 0.5 * (cov_cr1_cen + cov_cr1_cen.T)
        cen_ratio = float(np.trace(g_cen.T @ g_cen) / np.trace(g_mat.T @ g_mat))

        # Nullspace projector of CR1-cen and Hybrid covariance: Sigma_hyb = Sigma_CR1-cen + P_null Sigma_FP-Neff P_null
        ev_c, vec_c = np.linalg.eigh(cov_cr1_cen)
        null_mask = ev_c <= 1e-10 * max(ev_c.max(), 1e-12)
        p_null = vec_c[:, null_mask] @ vec_c[:, null_mask].T
        cov_hyb = cov_cr1_cen + p_null @ cov_fp @ p_null
        cov_hyb = 0.5 * (cov_hyb + cov_hyb.T)

        # Target eval matrices
        if tname == "wb":
            sub_ev = frames["test_ood"][frames["test_ood"]["y_true"].isin((1, 4))]
            y_ev = (sub_ev["y_true"] == 4).astype(int).to_numpy()
        elif tname == "missing":
            sub_ev = frames["test_ood"][frames["test_ood"]["y_true"].isin((1, 2, 4))]
            y_ev = (sub_ev["y_true"] == 2).astype(int).to_numpy()
        else:
            sub_ev = frames["test_ood"]
            y_ev = sub_ev["y_true"].isin((1, 2, 4)).astype(int).to_numpy()

        xb_ev = mod.design_matrix(sub_ev)
        mu_ev = xb_ev @ mod.theta_map
        null_frac_ood = float(np.mean(np.sum((xb_ev @ p_null) ** 2, axis=1) / np.sum(xb_ev**2, axis=1)))

        est_map = {
            "naive_laplace": mod.covs["naive_laplace"],
            "neff_laplace": mod.covs["neff_laplace"],
            "fp_neff_laplace": cov_fp,
            "cluster_cr1": cov_cr1,
            "cluster_cr1_cen": cov_cr1_cen,
            "hybrid_cr1_fp_null": cov_hyb,
        }
        for cname, cov in est_map.items():
            ev = np.linalg.eigvalsh(cov)
            assert ev.min() >= -1e-10, f"Non-PSD {tname} {cname}: min_eig={ev.min()}"
            rk = int((ev > 1e-10 * max(ev.max(), 1e-12)).sum())
            vz = np.clip(np.einsum("ni,ij,nj->n", xb_ev, cov, xb_ev), 0.0, None)
            sz = np.sqrt(vz)
            p_pr = np.clip(expit(mu_ev / np.sqrt(1.0 + (np.pi / 8.0) * vz)), 1e-12, 1.0 - 1e-12)
            acc = float(((p_pr >= 0.5) == y_ev).mean())
            nll = float(-np.mean(y_ev * np.log(p_pr) + (1 - y_ev) * np.log(1.0 - p_pr)))
            rows.append(
                {
                    "task": tname,
                    "n_train": mod.n_train,
                    "n_clusters": mod.n_clusters,
                    "d_aug": d_aug,
                    "neff_icc": round(mod.n_eff_icc, 2),
                    "estimator": cname,
                    "rank": rk,
                    "trace": round(float(ev.sum()), 4),
                    "max_eig": round(float(ev.max()), 4),
                    "min_eig": float(f"{ev.min():.3e}"),
                    "cr1_cen_trace_ratio": round(cen_ratio, 4),
                    "ood_nullspace_energy_frac": round(null_frac_ood, 4),
                    "ood_probit_acc": round(acc, 4),
                    "ood_probit_nll": round(nll, 4),
                    "ood_mean_sigz": round(float(sz.mean()), 4),
                    "ood_p95_sigz": round(float(np.percentile(sz, 95)), 4),
                }
            )
    pd.DataFrame(rows).to_csv(OUT_DIR / "covariance_spectrum_audit.csv", index=False)


def run_partition_distortion_audit() -> None:
    """Verify exact group-mass distortion of global T scaling vs node-wise calibration."""
    temp_val = 1.6819
    g1_grid = np.linspace(0.05, 0.95, 19)
    profiles = {
        "uniform": (np.array([1 / 3, 1 / 3, 1 / 3]), np.array([0.5, 0.5])),
        "sharp": (np.array([0.98, 0.01, 0.01]), np.array([0.98, 0.02])),
        "mixed": (np.array([0.5, 0.0, 0.5]), np.array([0.99, 0.01])),
    }
    res = {"temp": temp_val, "global_post_temp": {}, "node_wise_calibration_max_violation": 0.0}
    for name, (qt, qw) in profiles.items():
        max_d = 0.0
        for g in g1_grid:
            p = np.array([(1.0 - g) * qw[0], g * qt[0], g * qt[1], (1.0 - g) * qw[1], g * qt[2]])
            pt = np.power(np.clip(p, 1e-12, 1.0), 1.0 / temp_val)
            pt /= pt.sum()
            max_d = max(max_d, abs(float(pt[1] + pt[2] + pt[4]) - float(g)))
        res["global_post_temp"][name] = round(max_d, 4)

    # Check node-wise invariance numerically on 100 random states
    rng = np.random.default_rng(0)
    max_node_err = 0.0
    for _ in range(100):
        g_cal = float(expit(rng.normal() / 1.4))
        lt = rng.normal(size=3) / 1.2
        qt_cal = np.exp(lt - lt.max()); qt_cal /= qt_cal.sum()
        lw = rng.normal(size=2) / 1.3
        qw_cal = np.exp(lw - lw.max()); qw_cal /= qw_cal.sum()
        p_cal = np.array([(1 - g_cal) * qw_cal[0], g_cal * qt_cal[0], g_cal * qt_cal[1], (1 - g_cal) * qw_cal[1], g_cal * qt_cal[2]])
        max_node_err = max(max_node_err, abs(float(p_cal[[1, 2, 4]].sum()) - g_cal), abs(float(p_cal.sum()) - 1.0))
    res["node_wise_calibration_max_violation"] = float(f"{max_node_err:.3e}")
    (OUT_DIR / "partition_distortion_audit.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


def run_g2_and_baseline_audit(frames: dict[str, pd.DataFrame]) -> None:
    """Verify Physics performance on G2 (0 vs 3) and W_CAResNet baseline on all_valid."""
    out = {"physics_g2": {}, "scale_ladder_all_valid": {}}
    tr = frames["train"][frames["train"]["y_true"].isin((0, 3))]
    y_tr = (tr["y_true"] == 3).astype(int).to_numpy()
    for fname, cols in (("All60", PCOLS), ("Order48", ORDER48_COLS)):
        sc = StandardScaler().fit(extract_log1p_x(tr, cols))
        clf = LogisticRegression(C=0.1 * (2400.0 / len(tr)), max_iter=2000, random_state=0).fit(
            sc.transform(extract_log1p_x(tr, cols)), y_tr
        )
        sp_res = {}
        for sp in ("calib", "test", "test_ood"):
            sub = frames[sp][frames[sp]["y_true"].isin((0, 3))]
            p = clf.predict_proba(sc.transform(extract_log1p_x(sub, cols)))[:, 1]
            y = (sub["y_true"] == 3).astype(int).to_numpy()
            sp_res[sp] = {"acc": round(float(((p >= 0.5) == y).mean()), 4), "auc": round(float(roc_auc_score(y, p)), 4)}
        out["physics_g2"][fname] = sp_res

    sl = pd.read_csv(ROOT / "full_data_study/outputs/scale_ladder/summary.csv")
    sl_all = sl[sl["scale"] == "all_valid"]
    for _, r in sl_all.iterrows():
        key = f"{r['model']}|{r['split']}"
        out["scale_ladder_all_valid"][key] = {
            "window_acc": float(r["window_acc"]),
            "macro_f1": float(r["macro_f1"]),
            "file_vote_correct": str(r["file_vote_correct"]),
            "healthy_recall": float(r["healthy_recall"]),
            "broken_recall": float(r["broken_recall"]),
            "missing_tooth_recall": float(r["missing_tooth_recall"]),
            "root_crack_recall": float(r["root_crack_recall"]),
            "wear_recall": float(r["wear_recall"]),
            "ece": float(r["ece"]),
            "nll": float(r["nll"]),
        }
    (OUT_DIR / "g2_physics_vs_waveform.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache = ROOT / "full_data_study/cache"
    meta = pd.read_csv(cache / "all_valid_meta.csv")
    phys = np.load(cache / "all_valid_physics.npy")
    sidx = json.loads((cache / "scale_indices.json").read_text(encoding="utf-8"))

    run_file_inventory(meta, sidx)
    frames = {
        k: pd.concat([meta.iloc[v].reset_index(drop=True), pd.DataFrame(phys[v], columns=PCOLS)], axis=1)
        for k, v in sidx["all_valid"].items()
    }
    repro = run_repro_check(frames)
    run_wb_shift_audit(frames, repro["model_sc"])
    run_covariance_audit(frames, repro["model_sc"])
    run_partition_distortion_audit()
    run_g2_and_baseline_audit(frames)
    print("Phase 2 audit completed cleanly. Output dir:", OUT_DIR)


if __name__ == "__main__":
    main()
