"""Additional physics-only and reference-paper fusion baselines across completed scale-ladder checkpoints.

Uses cached scale-matched W_CAResNet_{split}.npz predictions and aligned 60-dim physics features.
Strictly CPU-only, zero test/OOD leakage (all fitting on source OOF/full, all T_post/thresholds on calib).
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
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
THIS_DIR = Path(__file__).resolve().parent
for p in (str(ROOT), str(THIS_DIR), str(ROOT / "024"), str(ROOT / "027")):
    if p not in sys.path:
        sys.path.insert(0, p)

from metrics_suite import classification_metrics, record_decision_metrics, trustworthiness_metrics  # noqa: E402
from routing_factorized import TOOTH_FAULTS, apply_temperature, factorized_posterior, fit_post_temperature  # noqa: E402


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


T021 = _load_mod("t021_eb", ROOT / "021/train.py")
PHYS027 = _load_mod("phys027_eb", ROOT / "027/physics_specialized.py")
FUS027 = _load_mod("fus027_eb", ROOT / "027/hierarchical_fusion.py")
PCOLS = list(T021.PCOLS)


def _fit_predict_oof_and_full(make_estimator, x_src: np.ndarray, y_src: np.ndarray, spd_src: np.ndarray, x_targets: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    uniq = sorted(np.unique(spd_src).tolist())
    oof = np.zeros((len(y_src), 5), dtype=np.float64)
    for spd in uniq:
        held = spd_src == spd
        est = make_estimator().fit(x_src[~held], y_src[~held])
        oof[held] = est.predict_proba(x_src[held])
    full = make_estimator().fit(x_src, y_src)
    out = {"source_oof": oof}
    for sp, x_t in x_targets.items():
        out[sp] = full.predict_proba(x_t)
    return out


def _fit_phys_group2_binary(x_raw: np.ndarray, y: np.ndarray):
    mask = np.isin(y, (0, 3))
    yb = (y[mask] == 3).astype(int)
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced", random_state=0),
    ).fit(PHYS027.transform(x_raw[mask]), yb)


def _df_to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    return "\n".join([
        "| " + " | ".join(str(c) for c in cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
        *["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False, name=None)],
    ])


def evaluate_scale(
    scale_name: str,
    meta_df: pd.DataFrame,
    phys_all: np.ndarray,
    scale_idx: dict[str, list[int]],
    ladder_dir: Path,
) -> list[dict]:
    sdir = ladder_dir / f"scale_{scale_name}"
    split_map = {"train": "source_oof", "calib": "calib", "test": "test", "test_ood": "test_ood"}
    frames, w_cal_map, x_raw_map, x_log_map, y_map, files_map = {}, {}, {}, {}, {}, {}

    for raw_sp, sp in split_map.items():
        npz_p = sdir / f"W_CAResNet_{sp}.npz"
        if not npz_p.exists():
            raise FileNotFoundError(f"Missing cached W predictions for scale={scale_name}: {npz_p}")
        idxs = np.asarray(scale_idx[raw_sp], dtype=np.int64)
        df_sp = meta_df.iloc[idxs].reset_index(drop=True)
        arr = np.load(npz_p)
        if not np.array_equal(arr["y_true"], df_sp["y_true"].to_numpy(dtype=int)):
            raise ValueError(f"Label alignment mismatch at scale={scale_name}, split={sp}")
        frames[sp] = df_sp
        w_cal_map[sp] = np.clip(arr["prob"].astype(np.float64), 1e-12, 1.0)
        w_cal_map[sp] /= w_cal_map[sp].sum(axis=1, keepdims=True)
        xr = phys_all[idxs].astype(np.float64)
        x_raw_map[sp] = xr
        x_log_map[sp] = np.log1p(np.maximum(xr, 0.0))
        y_map[sp] = df_sp["y_true"].to_numpy(dtype=int)
        files_map[sp] = df_sp["file"].to_numpy()

    spd_src = frames["source_oof"]["speed"].to_numpy(dtype=float)
    uniq_speeds = sorted(np.unique(spd_src).tolist())
    x_targets_log = {sp: x_log_map[sp] for sp in ("calib", "test", "test_ood")}

    # 1) Physics-only baselines
    p_lr_raw = _fit_predict_oof_and_full(
        lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced", random_state=0)),
        x_log_map["source_oof"], y_map["source_oof"], spd_src, x_targets_log,
    )
    tp_lr = T021.temperature(p_lr_raw["calib"], y_map["calib"])
    p_lr_cal = {sp: T021.calibrate(p_lr_raw[sp], tp_lr) for sp in frames}

    p_hgb_raw = _fit_predict_oof_and_full(
        lambda: HistGradientBoostingClassifier(max_iter=150, max_depth=6, learning_rate=0.08, random_state=0),
        x_log_map["source_oof"], y_map["source_oof"], spd_src, x_targets_log,
    )
    tp_hgb = T021.temperature(p_hgb_raw["calib"], y_map["calib"])
    p_hgb_cal = {sp: T021.calibrate(p_hgb_raw[sp], tp_hgb) for sp in frames}

    p_mlp_raw = _fit_predict_oof_and_full(
        lambda: make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=120, early_stopping=True, n_iter_no_change=10, random_state=0)),
        x_log_map["source_oof"], y_map["source_oof"], spd_src, x_targets_log,
    )
    tp_mlp = T021.temperature(p_mlp_raw["calib"], y_map["calib"])
    p_mlp_cal = {sp: T021.calibrate(p_mlp_raw[sp], tp_mlp) for sp in frames}

    # P_D2_PhysOnly: D2 coarse + 2-stage tooth3 + pure physics binary {0,3}
    n_src = len(y_map["source_oof"])
    oof_g1 = np.zeros(n_src, dtype=np.float64)
    oof_q2 = np.zeros((n_src, 3), dtype=np.float64)
    oof_g2 = np.zeros((n_src, 2), dtype=np.float64)
    for spd in uniq_speeds:
        held = spd_src == spd
        xr_tr, y_tr = x_raw_map["source_oof"][~held], y_map["source_oof"][~held]
        xr_te = x_raw_map["source_oof"][held]
        c_k = PHYS027.fit_coarse(xr_tr, y_tr, balanced=False)
        ts_k = PHYS027.fit_two_stage(xr_tr, y_tr)
        b2_k = _fit_phys_group2_binary(xr_tr, y_tr)
        oof_g1[held] = c_k.predict_proba(PHYS027.transform(xr_te))[:, 1]
        oof_q2[held] = PHYS027.predict_two_stage(ts_k, xr_te)
        oof_g2[held] = b2_k.predict_proba(PHYS027.transform(xr_te))
    c_full = PHYS027.fit_coarse(x_raw_map["source_oof"], y_map["source_oof"], balanced=False)
    ts_full = PHYS027.fit_two_stage(x_raw_map["source_oof"], y_map["source_oof"])
    b2_full = _fit_phys_group2_binary(x_raw_map["source_oof"], y_map["source_oof"])

    p_d2_raw = {"source_oof": FUS027.fuse_soft(oof_g1, oof_q2, oof_g2)}
    for sp in ("calib", "test", "test_ood"):
        g_sp = c_full.predict_proba(PHYS027.transform(x_raw_map[sp]))[:, 1]
        q_sp = PHYS027.predict_two_stage(ts_full, x_raw_map[sp])
        b2_sp = b2_full.predict_proba(PHYS027.transform(x_raw_map[sp]))
        p_d2_raw[sp] = FUS027.fuse_soft(g_sp, q_sp, b2_sp)
    tp_d2 = fit_post_temperature(p_d2_raw["calib"], y_map["calib"])
    p_d2_cal = {sp: apply_temperature(p_d2_raw[sp], tp_d2) for sp in frames}

    # 2) Reference-paper / classical fusion baselines (W_cal + P_LogReg)
    fusion_models: dict[str, dict[str, np.ndarray]] = {
        "P_LogReg": p_lr_cal,
        "P_D2_PhysOnly": p_d2_cal,
        "P_HGB": p_hgb_cal,
        "P_MLP": p_mlp_cal,
    }

    # Equal average & Max-prob weighting (021 baselines)
    avg_raw = {sp: 0.5 * w_cal_map[sp] + 0.5 * p_lr_cal[sp] for sp in frames}
    t_avg = fit_post_temperature(avg_raw["calib"], y_map["calib"])
    fusion_models["Fusion_EqualAvg"] = {sp: apply_temperature(avg_raw[sp], t_avg) for sp in frames}

    maxp_raw = {}
    for sp in frames:
        mw = w_cal_map[sp].max(axis=1, keepdims=True)
        mp = p_lr_cal[sp].max(axis=1, keepdims=True)
        a_w = mw / np.clip(mw + mp, 1e-12, None)
        maxp_raw[sp] = a_w * w_cal_map[sp] + (1.0 - a_w) * p_lr_cal[sp]
    t_maxp = fit_post_temperature(maxp_raw["calib"], y_map["calib"])
    fusion_models["Fusion_MaxProb"] = {sp: apply_temperature(maxp_raw[sp], t_maxp) for sp in frames}

    # Product of Experts (PoE) + T_post
    poe_raw = {}
    for sp in frames:
        lp = np.log(w_cal_map[sp]) + np.log(np.clip(p_lr_cal[sp], 1e-12, 1.0))
        lp -= lp.max(axis=1, keepdims=True)
        ex = np.exp(lp)
        poe_raw[sp] = ex / ex.sum(axis=1, keepdims=True)
    t_poe = fit_post_temperature(poe_raw["calib"], y_map["calib"])
    fusion_models["Fusion_PoE"] = {sp: apply_temperature(poe_raw[sp], t_poe) for sp in frames}

    # Hard tooth-fault routing B0 (021/023/024 baseline)
    b0_probs = {}
    for sp in frames:
        pp = p_lr_cal[sp].argmax(axis=1)
        use_p = np.isin(pp, TOOTH_FAULTS)[:, None]
        b0_probs[sp] = np.where(use_p, p_lr_cal[sp], w_cal_map[sp])
    fusion_models["Fusion_B0_HardRoute"] = b0_probs

    # 024/E2 Factorized without WB refinement + T_post
    e2_raw = {sp: factorized_posterior(w_cal_map[sp], p_lr_raw[sp]) for sp in frames}
    t_e2 = fit_post_temperature(e2_raw["calib"], y_map["calib"])
    fusion_models["Fusion_E2_Factorized"] = {sp: apply_temperature(e2_raw[sp], t_e2) for sp in frames}

    # Source-OOF Stacking LR on [log(W_cal), log(P_cal)]
    def _feat_stack(sp: str) -> np.ndarray:
        return np.concatenate([np.log(w_cal_map[sp]), np.log(np.clip(p_lr_cal[sp], 1e-12, 1.0))], axis=1)

    st_raw = _fit_predict_oof_and_full(
        lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced", random_state=0)),
        _feat_stack("source_oof"), y_map["source_oof"], spd_src, {sp: _feat_stack(sp) for sp in ("calib", "test", "test_ood")},
    )
    t_st = fit_post_temperature(st_raw["calib"], y_map["calib"])
    fusion_models["Fusion_Stacking_LR"] = {sp: apply_temperature(st_raw[sp], t_st) for sp in frames}

    rows = []
    for mname, p_dict in fusion_models.items():
        rec_dec = record_decision_metrics(frames, p_dict)
        for sp in ("source_oof", "calib", "test", "test_ood"):
            cls_m = classification_metrics(y_map[sp], p_dict[sp], files_map[sp])
            tru_m = trustworthiness_metrics(y_map[sp], p_dict[sp])
            rows.append({
                "scale": scale_name,
                "model": mname,
                "split": sp,
                "n_windows": cls_m["n_windows"],
                "n_files": cls_m["n_files"],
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
                "ece": tru_m["ece"],
                "nll": tru_m["nll"],
                "brier": tru_m["brier"],
                "err_auroc_msp": tru_m["err_auroc_msp"],
                "aurc_msp": tru_m["aurc_msp"],
                "rec_acc_B": rec_dec[sp]["record_acc_schemeB"],
                "rec_cov": rec_dec[sp]["coverage"],
                "rec_review_rate": rec_dec[sp]["human_review_rate"],
                "rec_sel_risk": rec_dec[sp]["selective_risk"],
                "rec_cost": rec_dec[sp]["policy_cost"],
            })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=THIS_DIR / "cache")
    ap.add_argument("--ladder-dir", type=Path, default=THIS_DIR / "outputs" / "scale_ladder")
    ap.add_argument("--output", type=Path, default=THIS_DIR / "outputs" / "extra_baselines")
    ap.add_argument("--scales", nargs="+", default=["300", "1000", "2000", "4000", "all_valid"])
    a = ap.parse_args()

    t0 = time.time()
    a.output.mkdir(parents=True, exist_ok=True)
    meta_df = pd.read_csv(a.cache_dir / "all_valid_meta.csv")
    phys_all = np.load(a.cache_dir / "all_valid_physics.npy")
    scale_indices = json.loads((a.cache_dir / "scale_indices.json").read_text(encoding="utf-8"))

    all_rows = []
    for sc in a.scales:
        if not (a.ladder_dir / f"scale_{sc}" / "W_CAResNet_test_ood.npz").exists():
            print(f"[extra_baselines] Skipping incomplete scale={sc}", flush=True)
            continue
        t_s = time.time()
        rows_sc = evaluate_scale(sc, meta_df, phys_all, scale_indices[sc], a.ladder_dir)
        all_rows.extend(rows_sc)
        print(f"[extra_baselines] scale={sc} complete in {time.time()-t_s:.1f}s ({len(rows_sc)} rows)", flush=True)

    df = pd.DataFrame(all_rows)
    df.to_csv(a.output / "summary.csv", index=False)
    cls_cols = ["scale", "split", "model", "window_acc", "macro_f1", "file_vote_correct", "broken_harm", "healthy_recall", "wear_recall"]
    tru_cols = ["scale", "split", "model", "ece", "nll", "brier", "err_auroc_msp", "aurc_msp", "rec_acc_B", "rec_cov", "rec_cost"]
    sub = df[df["split"].isin(["source_oof", "test", "test_ood"])]
    md = [
        f"# Additional Physics-Only & Reference-Paper Fusion Baselines (runtime={time.time()-t0:.1f}s)",
        "",
        "## 1. Classification Performance",
        "",
        _df_to_md(sub[cls_cols]),
        "",
        "## 2. Trustworthiness & Operational Decisions",
        "",
        _df_to_md(sub[tru_cols]),
    ]
    (a.output / "RESULTS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (a.output / "results.json").write_text(json.dumps({"rows": all_rows, "elapsed_sec": round(time.time() - t0, 2)}, indent=2), encoding="utf-8")
    print(f"[extra_baselines] Saved -> {a.output} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
