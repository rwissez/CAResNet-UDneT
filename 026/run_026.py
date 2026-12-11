"""End-to-end Branch 026 runner: 026-Base, 026-A1..A3, 026-B1..B2, 026-C1..C3.

Canonical protocol: 40 files x 300 windows = 12,000 windows.
Anti-leakage: all hyperparameter and module selection uses strictly Source 4-speed
LOSO CV (train) and permitted calib-only fitting. test and exploratory test_ood
are strictly read-only evaluation outputs.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, log_loss

_ROOT = Path(__file__).resolve().parents[1]
_DIR_024 = _ROOT / "024"
_DIR_026 = Path(__file__).resolve().parent
for _p in (str(_DIR_024), str(_DIR_026)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import nested_wear as nw  # noqa: E402
from routing_factorized import (  # noqa: E402
    NAMES,
    apply_temperature,
    compute_metrics,
    factorized_posterior,
    fit_post_temperature,
)
from alignment_026 import (  # noqa: E402
    PCOLS,
    CoralAligner,
    LoadInvariantWB,
    MeanAligner,
    extract_spectral_energy_ratios,
    physics_log1p_from_frame,
    raw_physics_from_frame,
)
from calibration_026 import (  # noqa: E402
    TAU_REF_E2B,
    HierarchicalWBCalibrator,
    QuadraticRegBCTS,
    apply_shift_mod_temperature,
)
from decision_026 import (  # noqa: E402
    aggregate_record_026,
    decide_record_priority,
    expected_accept_cost,
    proxy_error_metrics,
    record_operational_summary,
)
from reassess_16rev import extract_16rev_from_mat  # noqa: E402


def _load_021():
    spec = importlib.util.spec_from_file_location("t021", _ROOT / "021" / "train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _nll(y_true: np.ndarray, prob: np.ndarray, eps: float = 1e-12) -> float:
    p = np.clip(prob, eps, 1.0)
    return float(-np.mean(np.log(p[np.arange(len(y_true)), y_true])))


def _ece_simple(y_true: np.ndarray, prob: np.ndarray, n_bins: int = 10) -> float:
    conf = prob.max(axis=1)
    corr = (prob.argmax(axis=1) == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & (conf <= hi if hi == 1.0 else conf < hi)
        if m.any():
            ece += float(m.mean()) * abs(float(corr[m].mean()) - float(conf[m].mean()))
    return float(ece)


def _build_wb_features(u_raw: np.ndarray, u_p_aligned: np.ndarray, feat_mode: str) -> np.ndarray:
    v_wb = extract_spectral_energy_ratios(u_raw)
    if feat_mode == "v_wb":
        return v_wb
    if feat_mode == "v_wb+u_p":
        return np.concatenate([v_wb, u_p_aligned], axis=1)
    raise ValueError(f"Unknown wb feat_mode: {feat_mode}")


def _df_to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False, name=None)]
    return "\n".join([header, sep, *rows])


def run(
    pipeline: Path = _ROOT / "015" / "b" / "outputs_40" / "pipeline",
    features: Path = _ROOT / "024" / "outputs" / "features_300",
    out: Path = _DIR_026 / "outputs" / "run_300win",
    overwrite: bool = False,
) -> dict:
    if out.exists() and any(out.iterdir()):
        if not overwrite:
            raise ValueError(f"Output directory exists (pass --overwrite): {out}")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    t21 = _load_021()
    splits = ("source_oof", "calib", "test", "test_ood")

    phys = {s: pd.read_csv(features / f"{s}.csv") for s in ("train", "calib", "test", "test_ood")}
    wave = {s: pd.read_csv(pipeline / "A" / f"{s}.csv") for s in ("calib", "test", "test_ood")}
    oof = t21.load_oof(pipeline / "oof")

    frames = {"source_oof": t21.joined(oof, phys["train"])}
    for s in ("calib", "test", "test_ood"):
        frames[s] = t21.joined(wave[s], phys[s])

    expected_counts = {"source_oof": (6000, 20), "calib": (1500, 5), "test": (1500, 5), "test_ood": (3000, 10)}
    for s, (ew, ef) in expected_counts.items():
        if len(frames[s]) != ew or int(frames[s]["file"].nunique()) != ef:
            raise ValueError(f"{s} canonical check failed")
        frames[s]["window_sha256"] = frames[s]["window_sha256_w"]

    src = frames["source_oof"]
    cal = frames["calib"]
    y_map = {s: frames[s]["y_true"].to_numpy(dtype=int) for s in splits}
    files_map = {s: frames[s]["file"].to_numpy() for s in splits}
    speeds_src = src["speed"].to_numpy(dtype=float)
    uniq_speeds = sorted(np.unique(speeds_src).tolist())

    u_raw_map = {s: raw_physics_from_frame(frames[s], PCOLS) for s in splits}
    u_p_map = {s: physics_log1p_from_frame(frames[s], PCOLS) for s in splits}
    w_raw = {s: t21.w_prob(frames[s]) for s in splits}

    # --- Frozen 024/E2 and 024/E2b reference baselines ---
    p_oof_024 = np.zeros((len(src), 5), dtype=np.float64)
    p_models_fold = {}
    for spd in uniq_speeds:
        held = speeds_src == spd
        m_p = t21.fit_p(src.loc[~held])
        p_models_fold[spd] = m_p
        p_oof_024[held] = m_p.predict_proba(u_p_map["source_oof"][held])
    full_p = t21.fit_p(src)

    p_raw_024 = {
        "source_oof": p_oof_024,
        "calib": full_p.predict_proba(u_p_map["calib"]),
        "test": full_p.predict_proba(u_p_map["test"]),
        "test_ood": full_p.predict_proba(u_p_map["test_ood"]),
    }

    src_e1 = src.copy()
    cal_tp = t21.temperature(p_raw_024["calib"], y_map["calib"])
    src_e1["p_pred"] = t21.calibrate(p_raw_024["source_oof"], cal_tp).argmax(axis=1)
    wb_full_024, wb_cols_024, _, oof_e1_p, _ = nw.fit_deploy_wear_model(src_e1, gate_col="p_pred", base_col="p_pred")
    oof_score_map = dict(zip(oof_e1_p["sample_id"], oof_e1_p["wear_score"]))
    wear_024 = {"source_oof": np.array([oof_score_map[sid] for sid in src["sample_id"]], dtype=float)}
    for s in ("calib", "test", "test_ood"):
        wear_024[s] = nw.predict(wb_full_024, frames[s], wb_cols_024)

    e2_raw = {s: factorized_posterior(w_raw[s], p_raw_024[s]) for s in splits}
    t_e2 = fit_post_temperature(e2_raw["calib"], y_map["calib"])
    e2_probs = {s: apply_temperature(e2_raw[s], t_e2) for s in splits}

    e2b_raw = {s: factorized_posterior(w_raw[s], p_raw_024[s], q_wear=wear_024[s]) for s in splits}
    t_e2b = fit_post_temperature(e2b_raw["calib"], y_map["calib"])
    e2b_probs = {s: apply_temperature(e2b_raw[s], t_e2b) for s in splits}

    # --- 026-Base: Exact Identity Check vs 024/E2b ---
    zero_align = MeanAligner(alpha=0.0).fit(u_p_map["source_oof"], u_p_map["calib"], alpha=0.0)
    assert np.max(np.abs(zero_align.transform(u_p_map["test"]) - u_p_map["test"])) < 1e-12
    cal_id = HierarchicalWBCalibrator()
    cal_id.tau_wb, cal_id.b_wb, cal_id.t_post, cal_id._fitted = 1.0, 0.0, t_e2b, True
    p_base_test = cal_id.predict_proba(w_raw["test"], full_p.predict_proba(zero_align.transform(u_p_map["test"])), wear_024["test"])
    base_diff = float(np.max(np.abs(p_base_test - e2b_probs["test"])))
    if base_diff >= 1e-12:
        raise AssertionError(f"026-Base failed exact 024/E2b identity check: max_diff={base_diff}")

    # --- 026-A1: Source 4-speed LOSO selection of LoadInvariantWB ---
    best_a1 = {"f1": -1.0, "nll": 1e9, "mode": "v_wb", "c": 0.1}
    mask14_src = np.isin(y_map["source_oof"], (1, 4))
    y_bin_src = (y_map["source_oof"] == 4).astype(int)
    for feat_mode in ("v_wb", "v_wb+u_p"):
        x_all = _build_wb_features(u_raw_map["source_oof"], u_p_map["source_oof"], feat_mode)
        for c_val in (0.05, 0.1, 0.25, 0.5, 1.0):
            q_oof = np.zeros(len(src), dtype=np.float64)
            for spd in uniq_speeds:
                held = speeds_src == spd
                fit_m = (~held) & mask14_src
                wb_m = LoadInvariantWB(c=c_val).fit(x_all[fit_m], y_bin_src[fit_m])
                q_oof[held] = wb_m.predict_q_wear(x_all[held])
            f1_14 = float(f1_score(y_bin_src[mask14_src], (q_oof[mask14_src] >= 0.5).astype(int), average="macro"))
            nll_14 = float(log_loss(y_bin_src[mask14_src], np.clip(q_oof[mask14_src], 1e-7, 1 - 1e-7)))
            if (f1_14 > best_a1["f1"] + 1e-6) or (abs(f1_14 - best_a1["f1"]) <= 1e-6 and nll_14 < best_a1["nll"]):
                best_a1 = {"f1": f1_14, "nll": nll_14, "mode": feat_mode, "c": c_val}

    # Generate A1 predictions
    wb_mode = str(best_a1["mode"])
    wb_c = float(best_a1["c"])
    x_wb_src = _build_wb_features(u_raw_map["source_oof"], u_p_map["source_oof"], wb_mode)
    q_a1_oof = np.zeros(len(src), dtype=np.float64)
    for spd in uniq_speeds:
        held = speeds_src == spd
        fit_m = (~held) & mask14_src
        wb_fold = LoadInvariantWB(c=wb_c).fit(x_wb_src[fit_m], y_bin_src[fit_m])
        q_a1_oof[held] = wb_fold.predict_q_wear(x_wb_src[held])
    wb_full_a1 = LoadInvariantWB(c=wb_c).fit(x_wb_src[mask14_src], y_bin_src[mask14_src])

    q_a1 = {"source_oof": q_a1_oof}
    for s in ("calib", "test", "test_ood"):
        x_s = _build_wb_features(u_raw_map[s], u_p_map[s], wb_mode)
        q_a1[s] = wb_full_a1.predict_q_wear(x_s)

    a1_raw = {s: factorized_posterior(w_raw[s], p_raw_024[s], q_wear=q_a1[s]) for s in splits}
    t_a1 = fit_post_temperature(a1_raw["calib"], y_map["calib"])
    a1_probs = {s: apply_temperature(a1_raw[s], t_a1) for s in splits}

    # --- 026-A2: Mean-Only Alignment (alpha selected on Source 4-speed LOSO) ---
    best_a2 = {"nll": 1e9, "f1": -1.0, "alpha": 0.0}
    for alpha_cand in (0.0, 0.25, 0.5, 0.75, 1.0):
        p_loso = np.zeros((len(src), 5), dtype=np.float64)
        q_loso = np.zeros(len(src), dtype=np.float64)
        for spd in uniq_speeds:
            held = speeds_src == spd
            al_f = MeanAligner(alpha=alpha_cand).fit(u_p_map["source_oof"][~held], u_p_map["source_oof"][held])
            u_h = al_f.transform(u_p_map["source_oof"][held])
            p_loso[held] = p_models_fold[spd].predict_proba(u_h)
            x_h = _build_wb_features(u_raw_map["source_oof"][held], u_h, wb_mode)
            fit_m = (~held) & mask14_src
            wb_f = LoadInvariantWB(c=wb_c).fit(x_wb_src[fit_m], y_bin_src[fit_m])
            q_loso[held] = wb_f.predict_q_wear(x_h)
        e2b_loso = factorized_posterior(w_raw["source_oof"], p_loso, q_wear=q_loso)
        e2b_loso_t = apply_temperature(e2b_loso, 1.0 / TAU_REF_E2B)
        nll_val = _nll(y_map["source_oof"], e2b_loso_t)
        f1_val = float(f1_score(y_map["source_oof"], e2b_loso_t.argmax(axis=1), average="macro"))
        if (nll_val < best_a2["nll"] - 1e-6) or (abs(nll_val - best_a2["nll"]) <= 1e-6 and f1_val > best_a2["f1"]):
            best_a2 = {"nll": nll_val, "f1": f1_val, "alpha": float(alpha_cand)}

    best_alpha = float(best_a2["alpha"])
    # Apply winning MeanAligner on Condition 2 using unlabeled Calib
    mean_aligner = MeanAligner(alpha=best_alpha).fit(u_p_map["source_oof"], u_p_map["calib"], alpha=best_alpha)
    u_a2 = {"source_oof": np.zeros_like(u_p_map["source_oof"])}
    p_a2_raw = {"source_oof": np.zeros((len(src), 5), dtype=np.float64)}
    q_a2 = {"source_oof": np.zeros(len(src), dtype=np.float64)}
    d_align_a2 = {"source_oof": np.zeros(len(src), dtype=np.float64)}
    for spd in uniq_speeds:
        held = speeds_src == spd
        al_f = MeanAligner(alpha=best_alpha).fit(u_p_map["source_oof"][~held], u_p_map["source_oof"][held])
        u_h = al_f.transform(u_p_map["source_oof"][held])
        u_a2["source_oof"][held] = u_h
        d_align_a2["source_oof"][held] = al_f.shift_distance(u_h)
        p_a2_raw["source_oof"][held] = p_models_fold[spd].predict_proba(u_h)
        fit_m = (~held) & mask14_src
        wb_f = LoadInvariantWB(c=wb_c).fit(x_wb_src[fit_m], y_bin_src[fit_m])
        q_a2["source_oof"][held] = wb_f.predict_q_wear(_build_wb_features(u_raw_map["source_oof"][held], u_h, wb_mode))

    for s in ("calib", "test", "test_ood"):
        u_a2[s] = mean_aligner.transform(u_p_map[s])
        d_align_a2[s] = mean_aligner.shift_distance(u_a2[s])
        p_a2_raw[s] = full_p.predict_proba(u_a2[s])
        q_a2[s] = wb_full_a1.predict_q_wear(_build_wb_features(u_raw_map[s], u_a2[s], wb_mode))

    a2_raw = {s: factorized_posterior(w_raw[s], p_a2_raw[s], q_wear=q_a2[s]) for s in splits}
    t_a2 = fit_post_temperature(a2_raw["calib"], y_map["calib"])
    a2_probs = {s: apply_temperature(a2_raw[s], t_a2) for s in splits}

    # --- 026-A3: Damped Covariance CORAL Ablation (eta selected on Source LOSO) ---
    best_a3 = {"nll": 1e9, "eta": 0.1}
    for eta_cand in (0.1, 0.25, 0.5, 1.0):
        p_loso = np.zeros((len(src), 5), dtype=np.float64)
        q_loso = np.zeros(len(src), dtype=np.float64)
        for spd in uniq_speeds:
            held = speeds_src == spd
            al_f = CoralAligner(alpha=best_alpha, eta=eta_cand).fit(u_p_map["source_oof"][~held], u_p_map["source_oof"][held])
            u_h = al_f.transform(u_p_map["source_oof"][held])
            p_loso[held] = p_models_fold[spd].predict_proba(u_h)
            fit_m = (~held) & mask14_src
            wb_f = LoadInvariantWB(c=wb_c).fit(x_wb_src[fit_m], y_bin_src[fit_m])
            q_loso[held] = wb_f.predict_q_wear(_build_wb_features(u_raw_map["source_oof"][held], u_h, wb_mode))
        e2b_l = apply_temperature(factorized_posterior(w_raw["source_oof"], p_loso, q_wear=q_loso), 1.0 / TAU_REF_E2B)
        nll_val = _nll(y_map["source_oof"], e2b_l)
        if nll_val < best_a3["nll"]:
            best_a3 = {"nll": nll_val, "eta": float(eta_cand)}

    best_eta = float(best_a3["eta"])
    coral_aligner = CoralAligner(alpha=best_alpha, eta=best_eta).fit(u_p_map["source_oof"], u_p_map["calib"])
    p_a3_raw = {"source_oof": np.zeros((len(src), 5), dtype=np.float64)}
    q_a3 = {"source_oof": np.zeros(len(src), dtype=np.float64)}
    for spd in uniq_speeds:
        held = speeds_src == spd
        al_f = CoralAligner(alpha=best_alpha, eta=best_eta).fit(u_p_map["source_oof"][~held], u_p_map["source_oof"][held])
        u_h = al_f.transform(u_p_map["source_oof"][held])
        p_a3_raw["source_oof"][held] = p_models_fold[spd].predict_proba(u_h)
        fit_m = (~held) & mask14_src
        wb_f = LoadInvariantWB(c=wb_c).fit(x_wb_src[fit_m], y_bin_src[fit_m])
        q_a3["source_oof"][held] = wb_f.predict_q_wear(_build_wb_features(u_raw_map["source_oof"][held], u_h, wb_mode))
    for s in ("calib", "test", "test_ood"):
        u_s = coral_aligner.transform(u_p_map[s])
        p_a3_raw[s] = full_p.predict_proba(u_s)
        q_a3[s] = wb_full_a1.predict_q_wear(_build_wb_features(u_raw_map[s], u_s, wb_mode))
    a3_raw = {s: factorized_posterior(w_raw[s], p_a3_raw[s], q_wear=q_a3[s]) for s in splits}
    t_a3 = fit_post_temperature(a3_raw["calib"], y_map["calib"])
    a3_probs = {s: apply_temperature(a3_raw[s], t_a3) for s in splits}

    # --- 026-B1 (Primary) & 026-B2 (Control): Regularizer selection strictly on Source 4-speed cross-fit ---
    reg_grid = ((0.01, 0.01), (0.05, 0.05), (0.1, 0.1), (0.5, 0.5))
    best_b1_reg = {"nll": 1e9, "lam": (0.1, 0.1)}
    best_b2_reg = {"nll": 1e9, "lam": (0.05, 0.05)}
    for lam_t, lam_b in reg_grid:
        nll_b1_folds, nll_b2_folds = [], []
        for pseudo_cal_spd in uniq_speeds:
            pc = speeds_src == pseudo_cal_spd
            ev = ~pc
            c1 = HierarchicalWBCalibrator().fit(
                w_raw["source_oof"][pc], p_a2_raw["source_oof"][pc], q_a2["source_oof"][pc],
                y_map["source_oof"][pc], lam_tau_wb=lam_t, lam_b_wb=lam_b,
            )
            p1_ev = c1.predict_proba(w_raw["source_oof"][ev], p_a2_raw["source_oof"][ev], q_a2["source_oof"][ev])
            nll_b1_folds.append(_nll(y_map["source_oof"][ev], p1_ev))

            c2 = QuadraticRegBCTS().fit(a2_raw["source_oof"][pc], y_map["source_oof"][pc], lam_tau=lam_t, lam_b=lam_b)
            p2_ev = c2.predict_proba(a2_raw["source_oof"][ev])
            nll_b2_folds.append(_nll(y_map["source_oof"][ev], p2_ev))
        m1, m2 = float(np.mean(nll_b1_folds)), float(np.mean(nll_b2_folds))
        if m1 < best_b1_reg["nll"]:
            best_b1_reg = {"nll": m1, "lam": (lam_t, lam_b)}
        if m2 < best_b2_reg["nll"]:
            best_b2_reg = {"nll": m2, "lam": (lam_t, lam_b)}

    lam_t_b1, lam_b_b1 = best_b1_reg["lam"]
    cal_b1 = HierarchicalWBCalibrator().fit(
        w_raw["calib"], p_a2_raw["calib"], q_a2["calib"], y_map["calib"],
        lam_tau_wb=lam_t_b1, lam_b_wb=lam_b_b1,
    )
    b1_unscaled = {s: cal_b1.predict_unscaled_hier(w_raw[s], p_a2_raw[s], q_a2[s]) for s in splits}
    b1_probs = {s: cal_b1.predict_proba(w_raw[s], p_a2_raw[s], q_a2[s]) for s in splits}

    # Verify exact B1 partition preservation on test & test_ood
    for s in splits:
        g14_drift = float(np.max(np.abs((b1_unscaled[s][:, 1] + b1_unscaled[s][:, 4]) - (a2_raw[s][:, 1] + a2_raw[s][:, 4]))))
        g2_drift = float(np.max(np.abs((b1_unscaled[s][:, 0] + b1_unscaled[s][:, 3]) - (a2_raw[s][:, 0] + a2_raw[s][:, 3]))))
        if g14_drift > 1e-11 or g2_drift > 1e-11:
            raise AssertionError(f"026-B1 partition drift exceeded 1e-11 on {s}: g14={g14_drift}, g2={g2_drift}")

    lam_t_b2, lam_b_b2 = best_b2_reg["lam"]
    cal_b2 = QuadraticRegBCTS().fit(a2_raw["calib"], y_map["calib"], lam_tau=lam_t_b2, lam_b=lam_b_b2)
    b2_probs = {s: cal_b2.predict_proba(a2_raw[s]) for s in splits}

    # --- Collect Window Metrics Table ---
    models = {
        "024_E2": e2_probs,
        "024_E2b": e2b_probs,
        "026_A1_invWB": a1_probs,
        "026_A2_meanAlign": a2_probs,
        "026_A3_coralAbl": a3_probs,
        "026_B1_hierCal": b1_probs,
        "026_B2_regBCTS_ctrl": b2_probs,
    }
    comp_rows = []
    proxy_summary = {}
    for mname, p_dict in models.items():
        proxy_summary[mname] = {}
        for s in splits:
            prob = p_dict[s]
            pred = prob.argmax(axis=1)
            met = compute_metrics(y_map[s], prob, pred, files_map[s], w_raw[s].argmax(axis=1), n_boot=500)
            p_branch = p_a2_raw[s] if mname.startswith("026_A2") or mname.startswith("026_B") else p_raw_024[s]
            px = proxy_error_metrics(y_map[s], prob, w_raw[s], p_branch, d_align_a2[s])
            proxy_summary[mname][s] = px
            comp_rows.append(
                {
                    "split": s,
                    "model": mname,
                    "window_acc": met["window_acc"],
                    "macro_f1": met["macro_f1"],
                    "file_vote_correct": met["file_vote_correct"],
                    "file_prob_correct": met["file_prob_correct"],
                    "healthy_recall": met["healthy_recall"],
                    "broken_recall": met["broken_recall"],
                    "missing_tooth_recall": met["missing_tooth_recall"],
                    "root_crack_recall": met["root_crack_recall"],
                    "wear_recall": met["wear_recall"],
                    "wear_precision": met["wear_precision"],
                    "broken_harm": met["broken_harm"],
                    "ece": met["ece"],
                    "nll": met["nll"],
                    "brier": met["brier"],
                    "err_auroc_ent": px["err_auroc_entropy"],
                    "win_aurc_ent": px["win_aurc_entropy"],
                }
            )
    comp_df = pd.DataFrame(comp_rows)

    # --- 026-C1: Shift-Modulated T_eff Ablation (beta=0 vs beta>0) on source LOSO, calib, test, test_ood ---
    d0_src = float(np.quantile(d_align_a2["source_oof"], 0.95))
    best_beta = {"nll": 1e9, "beta": 0.0}
    c1_ablation = []
    for beta_cand in (0.0, 0.01, 0.02, 0.05):
        p_src_beta, _ = apply_shift_mod_temperature(b1_unscaled["source_oof"], d_align_a2["source_oof"], cal_b1.t_post, beta_cand, d0_src)
        nll_b = _nll(y_map["source_oof"], p_src_beta)
        if nll_b < best_beta["nll"] - 1e-6:
            best_beta = {"nll": nll_b, "beta": float(beta_cand)}
        row_b = {"beta": beta_cand}
        for s in splits:
            ps, _ = apply_shift_mod_temperature(b1_unscaled[s], d_align_a2[s], cal_b1.t_post, beta_cand, d0_src)
            h_mask = y_map[s] == 0
            e_acc_h = float(np.mean([expected_accept_cost(ps[i])[0] for i in np.where(h_mask)[0]]))
            px_b = proxy_error_metrics(y_map[s], ps, w_raw[s], p_a2_raw[s], d_align_a2[s])
            row_b[f"{s}_ece"] = round(_ece_simple(y_map[s], ps), 4)
            row_b[f"{s}_nll"] = round(_nll(y_map[s], ps), 4)
            row_b[f"{s}_healthy_Eacc0"] = round(e_acc_h, 4)
            row_b[f"{s}_win_aurc_ent"] = px_b["win_aurc_entropy"]
        c1_ablation.append(row_b)

    # --- 026-C2 & 026-C3: Record Aggregation (Scheme A vs B) & StrictPriorityAgent + 16-Rev Reassessment ---
    # Select Scheme A vs B strictly on source_oof record NLL
    rec_nll_ab = {}
    for sch in ("A", "B"):
        nlls = []
        for f in pd.unique(files_map["source_oof"]):
            m = files_map["source_oof"] == f
            pr = aggregate_record_026(b1_probs["source_oof"][m], scheme=sch)
            yt = int(y_map["source_oof"][m][0])
            nlls.append(-np.log(max(float(pr[yt]), 1e-12)))
        rec_nll_ab[sch] = float(np.mean(nlls))
    selected_scheme = "A" if rec_nll_ab["A"] <= rec_nll_ab["B"] else "B"

    # Fit tau_conf and tau_shift strictly on source_oof & calib (no test/test_ood leakage!)
    cal_confs, cal_d = [], []
    for f in pd.unique(files_map["calib"]):
        m = files_map["calib"] == f
        pr = aggregate_record_026(b1_probs["calib"][m], scheme=selected_scheme)
        cal_confs.append(float(pr.max()))
        cal_d.append(float(d_align_a2["calib"][m].mean()))
    src_d_recs = [float(d_align_a2["source_oof"][files_map["source_oof"] == f].mean()) for f in pd.unique(files_map["source_oof"])]
    tau_conf = float(np.quantile(cal_confs, 0.20))
    # Severe shift guard threshold set strictly above max observed normal source/calib aligned record distance
    tau_shift = float(max(np.max(src_d_recs), np.max(cal_d)) * 1.50)

    def _run_agent_on_split(s: str, scheme: str, use_16rev: bool) -> tuple[dict, list[dict]]:
        decs, rec_rows = [], []
        y_recs = []
        fs_arr = files_map[s]
        for f in pd.unique(fs_arr):
            m = fs_arr == f
            yt = int(y_map[s][m][0])
            y_recs.append(yt)
            pr = aggregate_record_026(b1_probs[s][m], scheme=scheme)
            dr = float(d_align_a2[s][m].mean())
            spd = float(frames[s].loc[m, "speed"].iloc[0])
            mat_path = Path(str(frames[s].loc[m, "group"].iloc[0]))

            def _reassess_mat(mp=mat_path, sp=spd, w_rec=w_raw[s][m], d_rec=dr):
                raw16 = extract_16rev_from_mat(mp, speed_hz=sp, segments=24)
                up16 = np.log1p(np.maximum(raw16, 0.0))
                up16_al = mean_aligner.transform(up16)
                p_p16 = full_p.predict_proba(up16_al)
                x_wb16 = _build_wb_features(raw16, up16_al, wb_mode)
                q16 = wb_full_a1.predict_q_wear(x_wb16)
                # Use record-aligned window W probabilities averaged alongside 16-rev physics segments
                w_mean = np.broadcast_to(w_rec.mean(axis=0, keepdims=True), (len(raw16), 5))
                probs16 = cal_b1.predict_proba(w_mean, p_p16, q16)
                return aggregate_record_026(probs16, scheme=scheme)

            res = decide_record_priority(
                pr,
                dr,
                tau_shift=tau_shift,
                tau_conf=tau_conf,
                reassess_fn=_reassess_mat if use_16rev else None,
                reassess_margin=0.15,
                wear_guard=True,
            )
            decs.append(res)
            rec_rows.append(
                {
                    "split": s,
                    "scheme": scheme,
                    "use_16rev": use_16rev,
                    "file": str(f),
                    "speed": spd,
                    "true_class": NAMES[yt],
                    "pred_class": NAMES[res["final_pred"]],
                    "correct": int(res["final_pred"] == yt),
                    "action": res["action"],
                    "reason": res["reason"],
                    "d_align_r": round(dr, 4),
                    "c_r": round(res["c_r"], 4),
                    "e_accept": round(res["e_accept"], 4),
                }
            )
        summ = record_operational_summary(decs, np.array(y_recs, dtype=int))
        return summ, rec_rows

    rec_summaries = {}
    all_rec_rows = []
    for sch in ("A", "B"):
        for use_16 in (False, True):
            key = f"scheme_{sch}_16rev_{int(use_16)}"
            rec_summaries[key] = {}
            for s in splits:
                sm, rrows = _run_agent_on_split(s, sch, use_16)
                rec_summaries[key][s] = sm
                all_rec_rows.extend(rrows)

    # Save structured artifacts
    comp_df.to_csv(out / "comparison.csv", index=False)
    rec_df = pd.DataFrame(all_rec_rows)
    rec_df.to_csv(out / "record_decisions.csv", index=False)

    payload = {
        "base_identity_max_diff": base_diff,
        "selected_params_source_loso_only": {
            "a1_wb_mode": wb_mode,
            "a1_wb_c": wb_c,
            "a2_alpha": best_alpha,
            "a3_eta_ablation": best_eta,
            "b1_lam_tau_wb": lam_t_b1,
            "b1_lam_b_wb": lam_b_b1,
            "b2_lam_tau": lam_t_b2,
            "b2_lam_b": lam_b_b2,
            "c1_beta_loso": best_beta["beta"],
            "c2_selected_scheme": selected_scheme,
            "c2_source_rec_nll": rec_nll_ab,
        },
        "fitted_calib_params": {
            "t_e2": float(t_e2),
            "t_e2b": float(t_e2b),
            "t_a1": float(t_a1),
            "t_a2": float(t_a2),
            "t_a3": float(t_a3),
            "b1_tau_wb": float(cal_b1.tau_wb),
            "b1_b_wb": float(cal_b1.b_wb),
            "b1_t_post": float(cal_b1.t_post),
            "b2_tau": float(cal_b2.tau),
            "b2_b": [float(x) for x in cal_b2.b],
            "tau_conf": tau_conf,
            "tau_shift": tau_shift,
            "d0_src_q95": d0_src,
        },
        "c1_shift_mod_ablation": c1_ablation,
        "record_operational_summaries": rec_summaries,
    }
    (out / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Build RESULTS.md
    lines = [
        "# Branch 026 Experimental Results",
        "",
        "> **Protocol**: 40 files x 300 windows = 12,000 windows (`train=20`, `calib=5`, `test=5`, exploratory `test_ood=10`). "
        "All hyperparameters selected strictly on Source 4-speed LOSO CV; calibration params fitted strictly on `calib`. "
        "`test` and `test_ood` (exploratory) never touched model selection.",
        "",
        "## 1. Selected Hyperparameters & Fitted Calibration Parameters",
        "",
        f"- `026-Base` vs `024/E2b` max probability difference: `{base_diff:.3e}` (`< 1e-12` verified)",
        f"- **A1 (`LoadInvariantWB`)**: `mode={wb_mode}`, `C={wb_c}` (LOSO 14-Macro-F1={best_a1['f1']:.4f})",
        f"- **A2 (`MeanAligner` primary)**: `alpha={best_alpha}` (LOSO selected)",
        f"- **A3 (`CoralAligner` ablation)**: `eta={best_eta}` (LOSO selected)",
        f"- **B1 (`HierarchicalWBCalibrator` primary)**: `lam=({lam_t_b1},{lam_b_b1})`, `tau_wb={cal_b1.tau_wb:.4f}`, `b_wb={cal_b1.b_wb:.4f}`, `T_post={cal_b1.t_post:.4f}`",
        f"- **B2 (`QuadraticRegBCTS` control)**: `lam=({lam_t_b2},{lam_b_b2})`, `tau={cal_b2.tau:.4f}`, `b={[round(float(x), 4) for x in cal_b2.b]}`",
        f"- **C1 (`ShiftModTemp` LOSO `beta`)**: `{best_beta['beta']}`; **C2 (`Scheme A vs B`)**: `selected={selected_scheme}` (source NLL A={rec_nll_ab['A']:.4f}, B={rec_nll_ab['B']:.4f})",
        f"- **C3 thresholds (`calib`/`train` only)**: `tau_conf={tau_conf:.4f}`, `tau_shift={tau_shift:.2f}`",
        "",
        "## 2. Window & File Comparison Table",
        "",
        _df_to_markdown(comp_df),
        "",
        "## 3. Shift-Modulated Temperature (`026-C1`) Healthy Acceptance Cost Trade-Off",
        "",
        _df_to_markdown(pd.DataFrame(c1_ablation)),
        "",
        "## 4. Record-Level Operational Policy (`026-C2` & `026-C3`)",
        "",
    ]
    op_rows = []
    for key, sp_dict in rec_summaries.items():
        for s in splits:
            sm = sp_dict[s]
            op_rows.append(
                {
                    "config": key,
                    "split": s,
                    "rec_acc": sm["record_acc"],
                    "coverage": sm["coverage"],
                    "n_acc": sm["n_accepted"],
                    "n_err": sm["n_accepted_errors"],
                    "sel_risk": sm["selective_risk"],
                    "reassess_rate": sm["reassess_rate"],
                    "review_rate": sm["human_review_rate"],
                    "policy_cost": sm["policy_cost"],
                    "always_accept": sm["always_accept_cost"],
                }
            )
    lines.append(_df_to_markdown(pd.DataFrame(op_rows)))
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    res = run(overwrite=args.overwrite)
    print(json.dumps(res["selected_params_source_loso_only"], indent=2))
