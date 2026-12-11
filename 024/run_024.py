"""End-to-end 024 experiment runner on the canonical 300-window x 40-file protocol.

Evaluates:
  - W_only: frozen 4096-pt CAResNet (calibrated on calib)
  - P_only: 60-dim 8-rev physics LogisticRegression (source 4-speed OOF, calibrated on calib)
  - B0: P_fault3 hard routing (021/023 baseline)
  - B1: P_fault3 + 023 in-sample H4 wear override (audit of in-sample threshold leak)
  - E1_p_pred: P_fault3 + 024 nested speed-OOF wear override gated on p_pred == 1
  - E1_route_pred: P_fault3 + 024 nested speed-OOF wear override gated on route_pred == 1
  - E2: Factorized Hierarchical Posterior + post-factorization Temperature Scaling (calib)
  - E2b: Factorized Hierarchical Posterior + continuous source-OOF WB split + post-T (calib)

Also runs 024 record-level aggregation, uncertainty, cost-sensitive decision, and
risk-coverage evaluation on B0, E2, and E2b.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import nested_wear as nw  # noqa: E402
from decision_024 import evaluate_record_decisions  # noqa: E402
from routing_factorized import (  # noqa: E402
    NAMES,
    TOOTH_FAULTS,
    apply_temperature,
    compute_metrics,
    factorized_posterior,
    fit_post_temperature,
)


def _load_021():
    spec = importlib.util.spec_from_file_location("t021", ROOT / "021" / "train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_sha() -> str:
    try:
        out = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True)
        return out.strip()
    except Exception:
        return "unknown"


def _swap_broken_wear_probs(prob: np.ndarray, override_mask: np.ndarray) -> np.ndarray:
    """Keep probability simplex consistent when a hard broken->wear override fires."""
    out = np.asarray(prob, dtype=np.float64).copy()
    idx = np.asarray(override_mask, dtype=bool)
    if idx.any():
        b_vals = out[idx, 1].copy()
        w_vals = out[idx, 4].copy()
        out[idx, 4] = np.maximum(w_vals, b_vals)
        out[idx, 1] = np.minimum(w_vals, b_vals)
    return out


def _insample_023_threshold(src: pd.DataFrame, cols: list[str]) -> tuple[object, float]:
    """Reproduce 023/healthy_wear_suite.py's in-sample wear threshold selection for audit."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    s_mask = np.isin(src["y_true"].to_numpy(dtype=int), (1, 4))
    sub = src.loc[s_mask]
    X_sub = np.log1p(np.maximum(sub[cols].to_numpy(dtype=float), 0.0))
    yb = (sub["y_true"].to_numpy(dtype=int) == 4).astype(int)
    wb = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced", random_state=0),
    ).fit(X_sub, yb)
    s_score = wb.predict_proba(X_sub)[:, 1]
    best = {"tau": 1.0, "recall": 0.0, "precision": 1.0}
    for tau in np.quantile(s_score, np.linspace(0.05, 0.95, 37)):
        sel = s_score >= tau
        if not sel.any():
            continue
        prec = float(yb[sel].mean())
        rec = float(sel[yb == 1].mean())
        if prec >= 0.95 and rec > best["recall"]:
            best = {"tau": float(tau), "recall": rec, "precision": prec}
    return wb, float(best["tau"])


def _per_file_summary(
    split: str,
    model_name: str,
    frame: pd.DataFrame,
    prob: np.ndarray,
    pred: np.ndarray,
    base_pred: np.ndarray,
) -> list[dict]:
    y = frame["y_true"].to_numpy(dtype=int)
    files = frame["file"].to_numpy()
    speeds = frame["speed"].to_numpy(dtype=float)
    rows = []
    for f in pd.unique(files):
        m = files == f
        yt = int(y[m][0])
        vals, cnts = np.unique(pred[m], return_counts=True)
        vote_pred = int(vals[cnts.argmax()])
        prob_pred = int(prob[m].mean(axis=0).argmax())
        rows.append(
            {
                "split": split,
                "model": model_name,
                "file": str(f),
                "speed": float(speeds[m][0]),
                "true_class": NAMES[yt],
                "n_windows": int(m.sum()),
                "window_acc": round(float((pred[m] == y[m]).mean()), 4),
                "pred_vote": NAMES[vote_pred],
                "vote_correct": int(vote_pred == yt),
                "pred_prob": NAMES[prob_pred],
                "prob_correct": int(prob_pred == yt),
                "fix_vs_W": int(((base_pred[m] != y[m]) & (pred[m] == y[m])).sum()),
                "harm_vs_W": int(((base_pred[m] == y[m]) & (pred[m] != y[m])).sum()),
            }
        )
    return rows


def _df_to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False, name=None)]
    return "\n".join([header, sep, *rows])


def _write_markdown_report(
    out: Path,
    comp_df: pd.DataFrame,
    thresholds: dict,
    gate_report: dict,
    rc_df: pd.DataFrame,
) -> None:
    lines = [
        "# 024 实验报告：因子化层次后验与折外磨损审计（300 窗口 × 40 文件）",
        "",
        "> 口径：基于冻结的 `015/b/outputs_40/pipeline`（4096 点 CAResNet `W`）与同中心 8 转 60 维物理分支 `P`，"
        "严格按文件划分（train=20 文件/6000 窗，calib=5 文件/1500 窗，test=5 文件/1500 窗，test_ood=10 文件/3000 窗）。"
        "所有参数拟合仅用源域，所有温度与记录级阈值仅用 `calib`；因目标记录此前已被查看，本轮结论标注为探索性验证。",
        "",
        "## 1. 关键参数与阈值审计",
        "",
        f"- **W 单独温度** `T_W = {thresholds['T_W']:.4f}`；**P 单独温度** `T_P = {thresholds['T_P']:.4f}`",
        f"- **因子化后联合温度**：`T_post(E2) = {thresholds['T_post_E2']:.4f}`，`T_post(E2b) = {thresholds['T_post_E2b']:.4f}`",
        f"- **B1（023 样本内阈值）**：`tau_B1_insample = {thresholds['tau_B1_insample']:.4f}`",
        f"- **E1（024 严格嵌套速度 OOF 阈值，门控 `p_pred == 1`）**：`tau_E1_p_pred = {thresholds['tau_E1_p_pred']}`",
        f"- **E1（024 严格嵌套速度 OOF 阈值，门控 `route_pred == 1`）**：`tau_E1_route_pred = {thresholds['tau_E1_route_pred']}`",
        "",
        "## 2. 窗口级与文件级主对照表",
        "",
    ]
    sub_cols = [
        "split", "model", "window_acc", "macro_f1", "file_vote_correct", "file_prob_correct",
        "healthy_recall", "broken_recall", "missing_tooth_recall", "root_crack_recall", "wear_recall",
        "wear_precision", "broken_harm", "ece", "nll",
    ]
    lines.append(_df_to_markdown(comp_df[sub_cols]))
    lines.extend(["", "## 3. 记录级决策对比（B0 vs E2 vs E2b，test_ood 10 文件）", ""])
    rec_rows = []
    for rname, rep in gate_report["routes"].items():
        ood = rep["summary"]["test_ood"]
        for pol in ("policy_cost_conf", "policy_maxp_rule", "policy_legacy_022"):
            ps = ood[pol]
            rec_rows.append(
                {
                    "route": rname,
                    "policy": pol,
                    "record_acc_B": ood["record_acc_schemeB"],
                    "record_correct_B": ood["record_correct_schemeB"],
                    "coverage": ps["coverage"],
                    "n_accepted": ps["n_accepted"],
                    "n_errors": ps["n_errors"],
                    "selective_risk": ps["selective_risk"],
                    "wear_review": ps["wear_review_rate"],
                    "healthy_review": ps["healthy_review_rate"],
                    "policy_cost": ps["policy_cost"],
                    "always_accept_cost": ps["always_accept_cost"],
                }
            )
    lines.append(_df_to_markdown(pd.DataFrame(rec_rows)))
    lines.extend(["", "## 4. 事后风险-覆盖率排序（test_ood，0 接受风险记为 None）", ""])
    ood_rc = rc_df[rc_df["split"] == "test_ood"]
    lines.append(_df_to_markdown(ood_rc))
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(pipeline: Path, features: Path, out: Path, overwrite: bool = False) -> None:
    if out.exists() and any(out.iterdir()):
        if not overwrite:
            raise ValueError(f"output directory must be fresh (or pass --overwrite): {out}")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    t21 = _load_021()
    PCOLS = t21.PCOLS

    phys = {s: pd.read_csv(features / f"{s}.csv") for s in ("train", "calib", "test", "test_ood")}
    wave = {s: pd.read_csv(pipeline / "A" / f"{s}.csv") for s in ("calib", "test", "test_ood")}
    oof = t21.load_oof(pipeline / "oof")

    frames = {"source_oof": t21.joined(oof, phys["train"])}
    for s in ("calib", "test", "test_ood"):
        frames[s] = t21.joined(wave[s], phys[s])

    expected_counts = {"source_oof": (6000, 20), "calib": (1500, 5), "test": (1500, 5), "test_ood": (3000, 10)}
    for s, (ew, ef) in expected_counts.items():
        f = frames[s]
        if len(f) != ew or int(f["file"].nunique()) != ef:
            raise ValueError(f"{s} coverage mismatch: {len(f)} windows / {f['file'].nunique()} files != {ew}/{ef}")
        f["window_sha256"] = f["window_sha256_w"]

    src = frames["source_oof"]
    cal = frames["calib"]

    # 1) Physics branch P: 4-speed OOF on source, full source model for target
    p_oof_raw = np.zeros((len(src), 5), dtype=np.float64)
    for spd in sorted(src["speed"].unique()):
        held = src["speed"].to_numpy() == spd
        m_p = t21.fit_p(src.loc[~held])
        p_oof_raw[held] = m_p.predict_proba(t21.physics_x(src.loc[held]))
    full_p = t21.fit_p(src)

    w_raw = {s: t21.w_prob(frames[s]) for s in frames}
    p_raw = {
        "source_oof": p_oof_raw,
        "calib": full_p.predict_proba(t21.physics_x(cal)),
        "test": full_p.predict_proba(t21.physics_x(frames["test"])),
        "test_ood": full_p.predict_proba(t21.physics_x(frames["test_ood"])),
    }

    # Independent temperatures fitted on calib (used by W_only, P_only, B0, B1, E1)
    tw = t21.temperature(w_raw["calib"], cal["y_true"].to_numpy(dtype=int))
    tp = t21.temperature(p_raw["calib"], cal["y_true"].to_numpy(dtype=int))
    w_cal = {s: t21.calibrate(w_raw[s], tw) for s in frames}
    p_cal = {s: t21.calibrate(p_raw[s], tp) for s in frames}

    # 2) Nested speed-OOF wear model (024 E1_p_pred, E1_route_pred) & B1 (023 in-sample)
    src_e1 = src.copy()
    src_e1["p_pred"] = p_cal["source_oof"].argmax(axis=1)
    src_e1["route_pred"] = np.where(np.isin(src_e1["p_pred"], TOOTH_FAULTS), src_e1["p_pred"], w_cal["source_oof"].argmax(axis=1))

    wb_full, wb_cols, tau_e1_p, oof_e1_p, folds_e1_p = nw.fit_deploy_wear_model(
        src_e1, gate_col="p_pred", base_col="p_pred"
    )
    _, _, tau_e1_r, oof_e1_r, folds_e1_r = nw.fit_deploy_wear_model(
        src_e1, gate_col="route_pred", base_col="route_pred"
    )
    wb_b1, tau_b1_insample = _insample_023_threshold(src_e1, wb_cols)

    # Align source OOF wear scores back to src sample_id order
    oof_score_map = dict(zip(oof_e1_p["sample_id"], oof_e1_p["wear_score"]))
    wear_scores = {"source_oof": np.array([oof_score_map[sid] for sid in src["sample_id"]], dtype=float)}
    for s in ("calib", "test", "test_ood"):
        wear_scores[s] = nw.predict(wb_full, frames[s], wb_cols)

    wear_scores_b1 = {s: nw.predict(wb_b1, frames[s], wb_cols) for s in frames}

    # 3) Factorized Hierarchical Posterior (E2) & with continuous WB split (E2b)
    fact_raw = {s: factorized_posterior(w_raw[s], p_raw[s]) for s in frames}
    t_post_e2 = fit_post_temperature(fact_raw["calib"], cal["y_true"].to_numpy(dtype=int))
    e2_probs = {s: apply_temperature(fact_raw[s], t_post_e2) for s in frames}

    fact_wb_raw = {s: factorized_posterior(w_raw[s], p_raw[s], q_wear=wear_scores[s]) for s in frames}
    t_post_e2b = fit_post_temperature(fact_wb_raw["calib"], cal["y_true"].to_numpy(dtype=int))
    e2b_probs = {s: apply_temperature(fact_wb_raw[s], t_post_e2b) for s in frames}

    # 4) Build predictions and probabilities for all 8 models across all 4 splits
    model_outputs: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {
        m: {} for m in ("W_only", "P_only", "B0_P_fault3", "B1_023_insample", "E1_p_pred", "E1_route_pred", "E2_factorized", "E2b_factorized_wb")
    }
    trans_rows = []
    for s in ("source_oof", "calib", "test", "test_ood"):
        f = frames[s]
        wp = w_cal[s].argmax(axis=1)
        pp = p_cal[s].argmax(axis=1)
        use_p = np.isin(pp, TOOTH_FAULTS)
        b0_pred = np.where(use_p, pp, wp)
        b0_prob = np.where(use_p[:, None], p_cal[s], w_cal[s])

        b1_pred, b1_ov = nw.apply_override(b0_pred, b0_pred, wear_scores_b1[s], tau_b1_insample)
        b1_prob = _swap_broken_wear_probs(b0_prob, b1_ov)

        e1p_pred, e1p_ov = nw.apply_override(b0_pred, pp, wear_scores[s], tau_e1_p)
        e1p_prob = _swap_broken_wear_probs(b0_prob, e1p_ov)

        e1r_pred, e1r_ov = nw.apply_override(b0_pred, b0_pred, wear_scores[s], tau_e1_r)
        e1r_prob = _swap_broken_wear_probs(b0_prob, e1r_ov)

        e2_pred = e2_probs[s].argmax(axis=1)
        e2b_pred = e2b_probs[s].argmax(axis=1)

        model_outputs["W_only"][s] = (w_cal[s], wp)
        model_outputs["P_only"][s] = (p_cal[s], pp)
        model_outputs["B0_P_fault3"][s] = (b0_prob, b0_pred)
        model_outputs["B1_023_insample"][s] = (b1_prob, b1_pred)
        model_outputs["E1_p_pred"][s] = (e1p_prob, e1p_pred)
        model_outputs["E1_route_pred"][s] = (e1r_prob, e1r_pred)
        model_outputs["E2_factorized"][s] = (e2_probs[s], e2_pred)
        model_outputs["E2b_factorized_wb"][s] = (e2b_probs[s], e2b_pred)

        tdf = pd.DataFrame(
            {
                "split": s,
                "sample_id": f["sample_id"].to_numpy(),
                "window_sha256": f["window_sha256"].to_numpy(),
                "file": f["file"].to_numpy(),
                "speed": f["speed"].to_numpy(dtype=float),
                "y_true": f["y_true"].to_numpy(dtype=int),
                "pred_W": wp,
                "pred_P": pp,
                "pred_B0": b0_pred,
                "pred_B1": b1_pred,
                "pred_E1_p": e1p_pred,
                "pred_E1_r": e1r_pred,
                "pred_E2": e2_pred,
                "pred_E2b": e2b_pred,
                "wear_score_oof": np.round(wear_scores[s], 6),
            }
        )
        trans_rows.append(tdf)

    # 5) Compute window/file/calibration comparison table & per-file breakdown
    comp_rows, per_file_rows = [], []
    for s in ("source_oof", "calib", "test", "test_ood"):
        f = frames[s]
        y = f["y_true"].to_numpy(dtype=int)
        files_arr = f["file"].to_numpy()
        base_w = model_outputs["W_only"][s][1]
        for mname, mdata in model_outputs.items():
            prob, pred = mdata[s]
            metrics = compute_metrics(y, prob, pred, files_arr, base_w)
            comp_rows.append({"split": s, "model": mname, **metrics})
            per_file_rows.extend(_per_file_summary(s, mname, f, prob, pred, base_w))

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(out / "comparison.csv", index=False)
    pd.DataFrame(per_file_rows).to_csv(out / "per_file.csv", index=False)
    pd.concat(trans_rows, ignore_index=True).to_csv(out / "window_transitions.csv", index=False)

    # Save OOF fold audit and OOF scores
    folds_all = pd.concat(
        [folds_e1_p.assign(gate_col="p_pred"), folds_e1_r.assign(gate_col="route_pred")],
        ignore_index=True,
    )
    folds_all.to_csv(out / "folds.csv", index=False)
    oof_out = src_e1[["sample_id", "window_sha256", "file", "speed", "y_true", "p_pred", "route_pred"]].copy()
    oof_out["wear_score_oof"] = wear_scores["source_oof"]
    oof_out["e2_pred"] = e2_probs["source_oof"].argmax(axis=1)
    oof_out["e2b_pred"] = e2b_probs["source_oof"].argmax(axis=1)
    oof_out.to_csv(out / "oof_scores.csv", index=False)

    # 6) Record-level decision & risk-coverage evaluation on B0, E2, E2b
    phys_features = {
        "source_oof": phys["train"],
        "calib": phys["calib"],
        "test": phys["test"],
        "test_ood": phys["test_ood"],
    }
    b0_probs = {s: model_outputs["B0_P_fault3"][s][0] for s in frames}
    dec_b0 = evaluate_record_decisions(frames, b0_probs, w_cal, p_cal, phys_features, PCOLS, route_name="B0_P_fault3")
    dec_e2 = evaluate_record_decisions(frames, e2_probs, w_cal, p_cal, phys_features, PCOLS, route_name="E2_factorized")
    dec_e2b = evaluate_record_decisions(frames, e2b_probs, w_cal, p_cal, phys_features, PCOLS, route_name="E2b_factorized_wb")

    records_all = pd.concat([dec_b0["records_df"], dec_e2["records_df"], dec_e2b["records_df"]], ignore_index=True)
    records_all.to_csv(out / "records.csv", index=False)
    rc_all = pd.concat([dec_b0["risk_coverage_df"], dec_e2["risk_coverage_df"], dec_e2b["risk_coverage_df"]], ignore_index=True)
    rc_all.to_csv(out / "risk_coverage.csv", index=False)

    gate_report = {
        "routes": {
            "B0_P_fault3": {"summary": dec_b0["summary"], "gates": dec_b0["gates"], "aurc": dec_b0["aurc"], "calibration": dec_b0["calibration"]},
            "E2_factorized": {"summary": dec_e2["summary"], "gates": dec_e2["gates"], "aurc": dec_e2["aurc"], "calibration": dec_e2["calibration"]},
            "E2b_factorized_wb": {"summary": dec_e2b["summary"], "gates": dec_e2b["gates"], "aurc": dec_e2b["aurc"], "calibration": dec_e2b["calibration"]},
        }
    }
    (out / "gate_report.json").write_text(json.dumps(gate_report, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "diagnosis_examples.json").write_text(
        json.dumps(dec_e2["examples"] + dec_e2b["examples"], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    thresholds = {
        "T_W": round(tw, 6),
        "T_P": round(tp, 6),
        "T_post_E2": round(t_post_e2, 6),
        "T_post_E2b": round(t_post_e2b, 6),
        "tau_B1_insample": round(tau_b1_insample, 6),
        "tau_E1_p_pred": round(tau_e1_p, 6) if tau_e1_p is not None else None,
        "tau_E1_route_pred": round(tau_e1_r, 6) if tau_e1_r is not None else None,
        "decision_calib_E2": dec_e2["calibration"],
        "decision_calib_E2b": dec_e2b["calibration"],
    }
    (out / "thresholds.json").write_text(json.dumps(thresholds, indent=2, ensure_ascii=False), encoding="utf-8")

    protocol = {
        "status": "exploratory_verification",
        "git_sha": _git_sha(),
        "pipeline_source": str(pipeline),
        "features_source": str(features),
        "window_geometry": {"length": 4096, "stride": 2048, "windows_per_file": 300, "normalize": "per_window_std"},
        "physics_geometry": {"revolutions": 8, "points_per_rev": 256, "channels": [0, 1], "n_features": len(PCOLS)},
        "split_counts": {k: {"windows": v[0], "files": v[1]} for k, v in expected_counts.items()},
        "target_labels_fit": False,
        "calibration_labels_fit": "calib (condition 2, 20 Hz, 5 files) used ONLY for scalar temperature and decision threshold selection",
        "target_records_previously_inspected": True,
        "feature_csv_sha256": {s: _sha256_file(features / f"{s}.csv") for s in ("train", "calib", "test", "test_ood")},
    }
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_markdown_report(out, comp_df, thresholds, gate_report, rc_all)

    print("=== 024 COMPARISON (test & test_ood) ===")
    print(
        comp_df[comp_df["split"].isin(["test", "test_ood"])][
            ["split", "model", "window_acc", "macro_f1", "file_vote_correct", "file_prob_correct", "healthy_recall", "wear_recall", "wear_precision", "broken_harm", "ece"]
        ].to_string(index=False)
    )
    print(f"\nThresholds: {json.dumps(thresholds)}")
    print(f"Written -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", type=Path, default=ROOT / "015" / "b" / "outputs_40" / "pipeline")
    ap.add_argument("--features", type=Path, default=ROOT / "024" / "outputs" / "features_300")
    ap.add_argument("--out", type=Path, default=ROOT / "024" / "outputs" / "run_300win")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    run(args.pipeline, args.features, args.out, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
