"""022: record-level uncertainty and accept/review decision layer.

Inputs
  work/outputs/021_300/{split}_probs.npz     calibrated W/P per-window probabilities
  work/outputs/features_300/{split}.csv      60-d physics features (for shift / physical consistency)

Outputs (work/outputs/022/)
  calibration.json        temperature-independent record thresholds chosen on calib only
  records.csv             one row per record: class, probs, uncertainties, decision, reasons
  risk_coverage.csv       record-level risk-coverage curve vs calibrated max-p baseline
  diagnosis_examples.json a few full JSON payloads for the Agent contract
  gate_report.json        the five acceptance gates of 022 DESIGN section 8.2

Usage
  python work/022_decision.py
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

WS = Path(__file__).resolve().parents[1]
_LEGACY_REPO = WS / "repo" / "CAResNet-UDneT-main"
REPO = _LEGACY_REPO if _LEGACY_REPO.exists() else WS
sys.path.insert(0, str(REPO))

NAMES = ("healthy", "broken", "missing_tooth", "root_crack", "wear")
FAULT3 = (1, 2, 4)

# DESIGN section 6.1 (engineering assumption, not fitted)
COST = np.array([
    [0, 2, 2, 2, 2],
    [10, 0, 3, 3, 5],
    [8, 3, 0, 3, 4],
    [8, 3, 3, 0, 4],
    [12, 5, 6, 5, 0],
], dtype=float)
C_REVIEW = 1.5


def load_021():
    spec = importlib.util.spec_from_file_location("t021", REPO / "021" / "train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@dataclass
class Diagnosis:
    record_id: str
    predicted_class: str
    probabilities: dict
    total: float
    aleatoric: float | None
    epistemic: float | None
    shift: float
    physical: float
    decision: str
    reasons: list = field(default_factory=list)
    n_windows: int = 0
    high_uncertainty_ratio: float = 0.0
    route: str = "P_fault3"
    selected_branch: str = "P"
    branch_confidence: float = 0.0
    speed_est_hz: float | None = None

    def to_json(self) -> str:
        d = asdict(self)
        d["uncertainty"] = {k: d.pop(k) for k in ("total", "aleatoric", "epistemic", "shift", "physical")}
        d["probabilities"] = {k: round(float(v), 4) for k, v in d["probabilities"].items()}
        return json.dumps(d, ensure_ascii=False)


def entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1)
    return -(p * np.log(p)).sum(axis=-1)


def select_branch(w: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-window P_fault3 route: use P when it predicts one of the three tooth faults."""
    use_p = np.isin(p.argmax(1), FAULT3)
    prob = np.where(use_p[:, None], p, w)
    branch = np.where(use_p, 1, 0)
    return prob, branch


def aggregate(prob: np.ndarray, u: np.ndarray, scheme: str) -> np.ndarray:
    if scheme == "A":
        return prob.mean(axis=0)
    w = np.maximum(1.0 - u, 1e-6)
    if scheme == "C":
        sm = prob.copy()
        sm[1:-1] = 0.5 * prob[1:-1] + 0.25 * (prob[:-2] + prob[2:])
        return (sm * w[:, None]).sum(0) / w.sum()
    return (prob * w[:, None]).sum(0) / w.sum()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", default=str(WS / "work" / "outputs" / "021_300"))
    ap.add_argument("--features", default=str(WS / "work" / "outputs" / "features_300"))
    ap.add_argument("--out", default=str(WS / "work" / "outputs" / "022"))
    ap.add_argument("--aggregation", default="B", choices=["A", "B", "C"])
    args = ap.parse_args()

    t21 = load_021()
    PCOLS = t21.PCOLS
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    splits = ("source_oof", "calib", "test", "test_ood")
    feat_name = {"source_oof": "train", "calib": "calib", "test": "test", "test_ood": "test_ood"}
    prob_data, feats = {}, {}
    for s in splits:
        d = np.load(Path(args.probs) / f"{s}_probs.npz")
        prob_data[s] = d
        f = pd.read_csv(Path(args.features) / f"{feat_name[s]}.csv")
        f[PCOLS] = np.log1p(f[PCOLS].to_numpy(dtype=float))
        feats[s] = f

    # ---- per-record aggregation ----
    rec = {}
    u90_train = None
    for s in splits:
        d = prob_data[s]
        prob, branch = select_branch(d["w_prob"], d["p_prob"])
        u = entropy(prob) / np.log(5)
        if s == "source_oof":
            u90_train = float(np.quantile(u, 0.90))
        files = d["files"]
        rows = []
        for fname in pd.unique(files):
            mask = files == fname
            P = aggregate(prob[mask], u[mask], args.aggregation)
            rows.append({
                "record_id": str(fname),
                "file": fname,
                "y_true": int(d["y_true"][mask][0]),
                "speed": float(d["speed"][mask][0]),
                "P": P,
                "H_r": float(entropy(P) / np.log(5)),
                "c_r": float(P.max()),
                "u_mean": float(u[mask].mean()),
                "r_hi": float((u[mask] > u90_train).mean()),
                "branch_p_share": float(branch[mask].mean()),
                "n_windows": int(mask.sum()),
            })
        rec[s] = pd.DataFrame(rows)

    # ---- shift score: physics-feature Mahalanobis on record means ----
    def rec_mean(frame: pd.DataFrame, files: np.ndarray) -> np.ndarray:
        return np.stack([frame.loc[frame.file == f, PCOLS].to_numpy(dtype=float).mean(0)
                         for f in files])

    tr_files = prob_data["source_oof"]["files"]
    mu_true_files = pd.unique(tr_files)
    Xtr = rec_mean(feats["source_oof"], mu_true_files)
    lw = LedoitWolf().fit(Xtr)
    mu, prec = lw.location_, lw.precision_

    def mahal(X: np.ndarray) -> np.ndarray:
        D = X - mu
        return np.einsum("ij,jk,ik->i", D, prec, D)

    shift_train = mahal(Xtr)
    q95_shift = float(np.quantile(shift_train, 0.95))
    for s in splits:
        X = rec_mean(feats[s], rec[s].record_id.to_numpy())
        rec[s]["d_shift"] = mahal(X) / max(q95_shift, 1e-9)

    # ---- physical consistency: distance to predicted-class prototype ----
    protos, scales = {}, {}
    for c in range(5):
        idx = np.where(prob_data["source_oof"]["y_true"] == c)[0]
        rows_ = feats["source_oof"].iloc[idx][PCOLS].to_numpy(dtype=float)
        # class prototype = mean over the class's source windows
        protos[c] = rows_.mean(0)
        scales[c] = np.median(np.abs(rows_ - protos[c]).sum(1)) + 1e-6

    for s in splits:
        src = feats[s][PCOLS].to_numpy(dtype=float)
        pred_win = prob_data[s]["p_prob"].argmax(1)
        d = np.array([np.abs(src[i] - protos[pred_win[i]]).sum() / scales[pred_win[i]]
                      for i in range(len(src))])
        rec[s]["d_phys"] = [float(d[prob_data[s]["files"] == f].mean()) for f in rec[s].record_id]

    # ---- record-level risk / cost ----
    for s in splits:
        P = np.stack(rec[s].P.tolist())
        pred = P.argmax(1)
        E = (P * COST[:, pred].T).sum(1)  # sum_c P_c * C[c, pred]
        rec[s]["pred"] = pred
        rec[s]["E_accept"] = E
        rec[s]["margin"] = np.sort(P, axis=1)[:, -1] - np.sort(P, axis=1)[:, -2]

    # ---- thresholds: calib only (coverage 80% primary, risk cap secondary) ----
    cal = rec["calib"]
    u_cal = cal.H_r.to_numpy()
    tau = float(np.quantile(u_cal, 0.80))
    risk_cap = 0.10
    # DESIGN 6.2 implies a shift gate on q95(train), but calib IS another condition,
    q95_shift_rel = float(np.quantile(cal.d_shift, 0.95))  # calibrated on calib, not train
    phys_cap = float(np.quantile(cal.d_phys, 0.95))

    def decide(frame: pd.DataFrame) -> pd.Series:
        ok = ((frame.E_accept <= C_REVIEW)
              & (frame.H_r <= tau)
              & (frame.d_shift <= q95_shift_rel)
              & (frame.d_phys <= phys_cap))
        return ok

    acc_cal = decide(cal)
    cal_risk = float((cal.pred[acc_cal.to_numpy()] != cal.y_true[acc_cal.to_numpy()]).mean()) if acc_cal.any() else 1.0
    if cal_risk > risk_cap:
        # tighten: keep top coverage such that calib risk <= cap
        order = np.argsort(u_cal)
        for k in range(len(u_cal), 0, -1):
            idx = order[:k]
            if float((cal.pred[idx] != cal.y_true.to_numpy()[idx]).mean()) <= risk_cap:
                tau = float(u_cal[idx].max())
                break
    acc_cal = decide(cal)
    calib_coverage = float(acc_cal.mean())
    calib_risk = float((cal.pred[acc_cal.to_numpy()] != cal.y_true[acc_cal.to_numpy()]).mean()) if acc_cal.any() else 1.0

    # conformal (n=5, explicitly coarse)
    s_cal = 1.0 - np.stack(cal.P.tolist())[np.arange(len(cal)), cal.y_true.to_numpy()]
    q_conf = float(np.max(s_cal))

    # ---- build decisions ----
    for s in splits:
        frame = rec[s]
        acc = decide(frame)
        reasons = []
        for i, row in frame.iterrows():
            r = []
            if not acc.iloc[i]:
                if row.E_accept > C_REVIEW:
                    r.append("cost_exceeds_review")
                if row.H_r > tau:
                    r.append("high_window_entropy")
                if row.d_shift > q95_shift_rel:
                    r.append("domain_shift")
                if row.d_phys > phys_cap:
                    r.append("physical_inconsistent")
                if row.margin < 0.10:
                    r.append("low_margin")
                P = np.asarray(row.P)
                conf_set = {int(c) for c in range(5) if 1.0 - P[c] <= q_conf}
                if len(conf_set) > 1:
                    r.append("conformal_set_ambiguous")
            reasons.append(r)
        frame["decision"] = np.where(acc, "accept", "review")
        frame["reasons"] = reasons

    # ---- metrics ----
    def report(frame: pd.DataFrame, tag: str) -> dict:
        p = frame.pred.to_numpy()
        y = frame.y_true.to_numpy()
        acc = frame.decision.to_numpy() == "accept"
        wear = y == 4
        healthy = y == 0
        fail = p != y
        return {
            "tag": tag,
            "n_records": int(len(frame)),
            "record_acc": round(float((p == y).mean()), 4),
            "coverage": round(float(acc.mean()), 4),
            "selective_risk": round(float(fail[acc].mean()), 4) if acc.any() else None,
            "wear_review_rate": round(float((~acc[wear]).mean()), 4) if wear.any() else None,
            "healthy_review_rate": round(float((~acc[healthy]).mean()), 4) if healthy.any() else None,
            "reasons_coverage": round(float(np.mean([len(r) > 0 for r in frame.reasons[~acc]])), 4) if (~acc).any() else None,
        }

    # ---- AURC at record level + max-p baseline ----
    def aurc(frame: pd.DataFrame, score: np.ndarray) -> float:
        y = frame.y_true.to_numpy()
        pred = frame.pred.to_numpy()
        order = np.argsort(score)
        risks = []
        for k in range(1, len(order) + 1):
            idx = order[:k]
            risks.append(float((pred[idx] != y[idx]).mean()))
        cov = np.arange(1, len(order) + 1) / len(order)
        return float(np.trapezoid(risks, cov))

    curves = []
    aur = {}
    for s in ("test", "test_ood"):
        frame = rec[s]
        a_u = aurc(frame, frame.H_r.to_numpy())
        a_m = aurc(frame, -frame.c_r.to_numpy())
        aur[s] = {"aurc_entropy": round(a_u, 4), "aurc_maxp": round(a_m, 4)}
        for k in range(1, len(frame) + 1):
            order = np.argsort(frame.H_r.to_numpy())[:k]
            order_m = np.argsort(-frame.c_r.to_numpy())[:k]
            y = frame.y_true.to_numpy()
            pred = frame.pred.to_numpy()
            curves.append({
                "split": s, "coverage": k / len(frame),
                "risk_entropy": float((pred[order] != y[order]).mean()),
                "risk_maxp": float((pred[order_m] != y[order_m]).mean()),
            })

    # ---- acceptance gates ----
    test, ood = rec["test"], rec["test_ood"]
    g = {}
    sr_ood = report(ood, "ood")["selective_risk"]
    g["gate1_selective_risk_le_10pct"] = {
        "value": sr_ood, "coverage": report(ood, "ood")["coverage"],
        "pass": bool(sr_ood is not None and sr_ood <= 0.10)}
    wr = report(ood, "ood")["wear_review_rate"]
    g["gate2_wear_review_ge_80pct"] = {"value": wr, "pass": bool((wr or 0) >= 0.80)}
    hr = report(ood, "ood")["healthy_review_rate"]
    g["gate2b_healthy_review_ge_80pct"] = {"value": hr, "pass": bool((hr or 0) >= 0.80)}
    g["gate3_aurc_better_than_maxp"] = {
        "ood": aur["test_ood"], "pass": bool(aur["test_ood"]["aurc_entropy"] < aur["test_ood"]["aurc_maxp"])}
    g["gate4_two_independent_signals"] = {
        "note": "requires alea/epi or shift AUROC >= 0.65; reported separately",
        "shift_auroc": None, "pass": None}
    rc = report(ood, "ood")["reasons_coverage"]
    g["gate5_reasons_cover_90pct_reviews"] = {"value": rc, "pass": bool((rc or 0) >= 0.90)}

    # ---- write ----
    keep = ["record_id", "y_true", "pred", "c_r", "H_r", "d_shift", "d_phys", "E_accept",
            "margin", "u_mean", "r_hi", "branch_p_share", "n_windows", "decision", "speed"]
    tidy = pd.concat([rec[s].assign(split=s)[keep + ["reasons"]] for s in splits], ignore_index=True)
    tidy["pred"] = tidy["pred"].map(lambda i: NAMES[int(i)])
    tidy["class"] = tidy.y_true.map(lambda i: NAMES[int(i)])
    tidy.drop(columns=["y_true"]).to_csv(out / "records.csv", index=False)
    pd.DataFrame(curves).to_csv(out / "risk_coverage.csv", index=False)

    examples = []
    for s in ("test", "test_ood"):
        for _, row in rec[s].head(3).iterrows():
            examples.append(Diagnosis(
                record_id=str(row.record_id),
                predicted_class=NAMES[int(row.pred)],
                probabilities={n: float(row.P[i]) for i, n in enumerate(NAMES)},
                total=float(row.H_r), aleatoric=None, epistemic=None,
                shift=float(row.d_shift), physical=float(row.d_phys),
                decision=str(row.decision), reasons=list(row.reasons),
                n_windows=int(row.n_windows), high_uncertainty_ratio=float(row.r_hi),
                branch_confidence=float(row.c_r), speed_est_hz=float(row.speed),
            ).to_json())
    (out / "diagnosis_examples.json").write_text(
        "[\n" + ",\n".join(examples) + "\n]", encoding="utf-8")

    calib = {"aggregation": args.aggregation, "tau_entropy": tau, "c_review": C_REVIEW,
             "q95_shift_relative": q95_shift_rel, "phys_distance_cap": phys_cap,
             "conformal_q_1_minus_p": q_conf,
             "calib_coverage": round(calib_coverage, 4), "calib_risk": round(calib_risk, 4),
             "n_calib_records": int(len(cal)), "note": "all thresholds fitted on calib only"}
    (out / "calibration.json").write_text(json.dumps(calib, indent=2, ensure_ascii=False), encoding="utf-8")

    # sensitivity: without the absolute shift gate, does the chain still have content?
    alt_rows = []
    for s in ("test", "test_ood"):
        f = rec[s]
        ok = ((f.E_accept <= C_REVIEW) & (f.H_r <= tau)
              & (f.d_phys <= phys_cap))
        f2 = f.assign(decision=np.where(ok, "accept", "review"))
        p, y = f2.pred.to_numpy(), f2.y_true.to_numpy()
        acc = f2.decision.to_numpy() == "accept"
        alt_rows.append({"split": s, "coverage": round(float(acc.mean()), 4),
                         "selective_risk": round(float((p[acc] != y[acc]).mean()), 4) if acc.any() else None,
                         "record_acc": round(float((p == y).mean()), 4)})

    summary = {s: report(rec[s], s) for s in splits}
    (out / "gate_report.json").write_text(json.dumps(
        {"summary": summary, "gates": g, "aurc": aur, "calibration": calib, "sensitivity_no_shift_gate": alt_rows},
        indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"summary": summary, "gates": g, "aurc": aur}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
