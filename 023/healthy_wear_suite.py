"""023 E3/E4/E5: healthy 专项、wear-vs-broken 二判别、组合，以及 H1-H6 判定。

输入（全部由 P1/P2/P3 产出）：
  work/outputs/pipeline/A/{calib,test,test_ood}.csv   W 的逐窗 logits
  work/outputs/pipeline/A/train_oof.csv               源域 4 折 OOF
  work/outputs/features_300/{train,calib,test,test_ood}.csv   60 维物理特征
  work/outputs/021_300/{split}_windows.csv            基线路由（H1 对照）

输出：work/outputs/023/*.json + *.csv

用法：
  python work/023_suite.py
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

WS = Path(__file__).resolve().parents[1]
_LEGACY_REPO = WS / "repo" / "CAResNet-UDneT-main"
REPO = _LEGACY_REPO if _LEGACY_REPO.exists() else WS
sys.path.insert(0, str(REPO))

NAMES = ("healthy", "broken", "missing_tooth", "root_crack", "wear")
FAULT3 = (1, 2, 4)


def load_021():
    spec = importlib.util.spec_from_file_location("t021", REPO / "021" / "train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def file_vote(pred: np.ndarray, files: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    names = pd.unique(files)
    out = [int(pd.Series(pred[files == n]).mode().iloc[0]) for n in names]
    return names, np.asarray(out)


def metrics(frame: pd.DataFrame, pred: np.ndarray, base: np.ndarray, tag: str) -> dict:
    y = frame.y_true.to_numpy(dtype=int)
    files = frame.file.to_numpy()
    names, fpred = file_vote(pred, files)
    ftrue = np.asarray([int(y[files == n][0]) for n in names])
    wear_mask = y == 4
    healthy_mask = y == 0
    out = {
        "tag": tag,
        "n_windows": int(len(y)),
        "n_files": int(len(names)),
        "window_acc": round(float((pred == y).mean()), 4),
        "file_acc": round(float((fpred == ftrue).mean()), 4),
        "file_correct": f"{int((fpred == ftrue).sum())}/{len(names)}",
        "wear_recall": round(float((pred[wear_mask] == 4).mean()), 4) if wear_mask.any() else None,
        "wear_precision": round(float((y[pred == 4] == 4).mean()), 4) if (pred == 4).any() else None,
        "healthy_recall": round(float((pred[healthy_mask] == 0).mean()), 4) if healthy_mask.any() else None,
        "healthy_precision": round(float((y[pred == 0] == 0).mean()), 4) if (pred == 0).any() else None,
        "fix_vs_W": int(((base != y) & (pred == y)).sum()),
        "harm_vs_W": int(((base == y) & (pred != y)).sum()),
    }
    return out


def bootstrap_file_ci(frame: pd.DataFrame, pred: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict:
    """File-level bootstrap: files are the independent units, not windows."""
    rng = np.random.default_rng(seed)
    y = frame.y_true.to_numpy(dtype=int)
    files = frame.file.to_numpy()
    names = pd.unique(files)
    values = []
    for _ in range(n_boot):
        pick = rng.choice(names, size=len(names), replace=True)
        accs = []
        for f in pick:
            mask = files == f
            accs.append(float((pred[mask] == y[mask]).mean()))
        values.append(np.mean(accs))
    lo, hi = np.percentile(values, [2.5, 97.5])
    return {"mean": round(float(np.mean(values)), 4),
            "ci95": [round(float(lo), 4), round(float(hi), 4)]}


def perfile_norm(frame: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """E3a: per-file median / IQR normalisation of the 60 physics features."""
    out = frame.copy()
    g = frame.groupby("file", sort=False)
    med = g[cols].transform("median")
    q1 = g[cols].transform(lambda s: s.quantile(0.25))
    q3 = g[cols].transform(lambda s: s.quantile(0.75))
    iqr = (q3 - q1).replace(0, np.nan)
    out[cols] = ((frame[cols] - med) / iqr).fillna(0.0)
    return out


def fit_p_on(src: pd.DataFrame, cols: list[str]) -> object:
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced", random_state=0),
    ).fit(src[cols].to_numpy(dtype=float), src.y_true.to_numpy(dtype=int))


def oof_p(src: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Leave-one-speed-out P predictions, mirroring 021."""
    prob = np.zeros((len(src), 5))
    speeds = src.speed.to_numpy()
    for spd in sorted(pd.unique(speeds)):
        held = speeds == spd
        m = fit_p_on(src.loc[~held], cols)
        prob[held] = m.predict_proba(src.loc[held, cols].to_numpy(dtype=float))
    return prob


def route_pfault3(w_pred: np.ndarray, p_pred: np.ndarray) -> np.ndarray:
    return np.where(np.isin(p_pred, FAULT3), p_pred, w_pred)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", default=str(WS / "work" / "outputs" / "pipeline"))
    ap.add_argument("--features", default=str(WS / "work" / "outputs" / "features_300"))
    ap.add_argument("--baseline", default=str(WS / "work" / "outputs" / "021_300"))
    ap.add_argument("--out", default=str(WS / "work" / "outputs" / "023"))
    args = ap.parse_args()

    t21 = load_021()
    PCOLS = t21.PCOLS
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    pipe = Path(args.pipeline) / "A"
    feat = Path(args.features)
    phys = {s: pd.read_csv(feat / f"{s}.csv") for s in ("train", "calib", "test", "test_ood")}
    wave = {s: pd.read_csv(pipe / f"{s}.csv") for s in ("calib", "test", "test_ood")}
    oof = pd.read_csv(pipe / "train_oof.csv")

    src = t21.joined(oof, phys["train"])
    frames = {"source_oof": src}
    for s in ("calib", "test", "test_ood"):
        frames[s] = t21.joined(wave[s], phys[s])

    # ---- W branch probabilities (calibrated on calib, as 021 did) ----
    calib = frames["calib"]
    tw = t21.temperature(t21.w_prob(calib), calib.y_true.to_numpy())
    w_prob = {s: t21.calibrate(t21.w_prob(f), tw) for s, f in frames.items()}
    w_pred = {s: p.argmax(1) for s, p in w_prob.items()}

    # ---- P: global standardisation (baseline) vs per-file (E3a) ----
    X = {s: f.copy() for s, f in frames.items()}
    for s, f in X.items():
        f[PCOLS] = np.log1p(f[PCOLS].to_numpy(dtype=float))
    Xn = {s: perfile_norm(f, PCOLS) for s, f in X.items()}

    p_glob_full = fit_p_on(X["source_oof"], PCOLS)
    p_norm_full = fit_p_on(Xn["source_oof"], PCOLS)

    # E3c-free calibration temperatures for P (calib only, no target labels)
    tp_glob = t21.temperature(p_glob_full.predict_proba(X["calib"][PCOLS].to_numpy()), calib.y_true.to_numpy())
    tp_norm = t21.temperature(p_norm_full.predict_proba(Xn["calib"][PCOLS].to_numpy()), calib.y_true.to_numpy())

    p_prob = {}
    p_prob_norm = {}
    for s, f in X.items():
        p_prob[s] = t21.calibrate(p_glob_full.predict_proba(f[PCOLS].to_numpy()), tp_glob)
        p_prob_norm[s] = t21.calibrate(p_norm_full.predict_proba(Xn[s][PCOLS].to_numpy()), tp_norm)

    # ---- H1 baseline reproduction: P_fault3 route with global P ----
    report = {"H": {}}
    rows = []
    for s in ("test", "test_ood"):
        f = frames[s]
        base = w_pred[s]
        pred_route = route_pfault3(base, p_prob[s].argmax(1))
        rows.append(metrics(f, pred_route, base, f"route_global_{s}"))
        bn = bootstrap_file_ci(f, pred_route)
        rows[-1]["window_acc_ci"] = bn
    # H1 verdict against the 021 hard gates
    ood = next(r for r in rows if r["tag"].endswith("test_ood"))
    test = next(r for r in rows if r["tag"].endswith("test"))
    h1_pass = bool(
        ood["file_correct"].split("/")[0] != "0"
        and int(ood["file_correct"].split("/")[0]) >= 8
        and ood["window_acc"] >= 0.80
        and (ood["wear_recall"] or 0) >= 0.50
        and test["window_acc"] >= 0.80
    )
    report["H"]["H1_300window_route"] = {
        "pass": h1_pass,
        "ood_file": ood["file_correct"], "ood_window_acc": ood["window_acc"],
        "ood_wear_recall": ood["wear_recall"], "test_window_acc": test["window_acc"],
        "gate": "ood file >=8/10, ood windows >=80%, ood wear >=50%, test windows >=80%",
    }

    # ---- E3b: healthy one-class score ----
    healthy_src = X["source_oof"][X["source_oof"].y_true == 0][PCOLS].to_numpy(dtype=float)
    lw = LedoitWolf().fit(healthy_src)
    mu, prec = lw.location_, lw.precision_

    def mahal(frame: pd.DataFrame) -> np.ndarray:
        d = frame[PCOLS].to_numpy(dtype=float) - mu
        return np.einsum("ij,jk,ik->i", d, prec, d)

    score = {s: mahal(X[s]) for s in X}
    q95 = float(np.quantile(score["source_oof"][frames["source_oof"].y_true.to_numpy() == 0], 0.95))

    ood_f = frames["test_ood"]
    y_ood = ood_f.y_true.to_numpy(dtype=int)
    auc = float(roc_auc_score((y_ood == 0).astype(int), -score["test_ood"]))  # negative distance: higher = more healthy-like
    flagged = score["test_ood"] > q95
    veto_prec = float((y_ood[flagged] == 0).mean()) if flagged.any() else None
    veto_recall = float((flagged[y_ood == 0]).mean()) if (y_ood == 0).any() else None
    report["H"]["H3_healthy_oneclass"] = {
        "ood_auroc_healthy_vs_rest": round(auc, 4),
        "ood_auroc_note": "negative distance; raw distance AUROC is 1-this",
        "q95_source_healthy": round(q95, 4),
        "veto_flag_rate_ood": round(float(flagged.mean()), 4),
        "veto_precision": round(veto_prec, 4) if veto_prec is not None else None,
        "veto_recall": round(veto_recall, 4) if veto_recall is not None else None,
        "pass": bool(auc >= 0.80 and (veto_prec or 0) >= 0.90),
    }

    # ---- E3a verdict: healthy windows / files, global vs per-file ----
    h2 = {}
    for tag, prob in (("global", p_prob), ("perfile", p_prob_norm)):
        pred = prob["test_ood"].argmax(1)
        m = metrics(ood_f, pred, w_pred["test_ood"], f"P_{tag}_test_ood")
        names, fpred = file_vote(pred, ood_f.file.to_numpy())
        y_files = np.asarray([int(y_ood[ood_f.file.to_numpy() == n][0]) for n in names])
        healthy_files = [names[i] for i in range(len(names)) if y_files[i] == 0]
        healthy_ok = sum(1 for hn in healthy_files
                         if int(fpred[list(names).index(hn)]) == 0)
        other_acc = float(np.mean([int(fpred[i]) == y_files[i] for i in range(len(names)) if y_files[i] != 0]))
        h2[tag] = {**m, "healthy_file_correct": f"{healthy_ok}/{len(healthy_files)}",
                   "other_file_acc": round(other_acc, 4)}
    base_healthy = h2["global"]["healthy_recall"] or 0.0
    new_healthy = h2["perfile"]["healthy_recall"] or 0.0
    drop = (h2["global"]["other_file_acc"] or 0) - (h2["perfile"]["other_file_acc"] or 0)
    report["H"]["H2_perfile_norm"] = {
        "global": h2["global"], "perfile": h2["perfile"],
        "healthy_window_gain": round(new_healthy - base_healthy, 4),
        "other_class_drop": round(float(drop), 4),
        "pass": bool(new_healthy >= 0.60 and drop <= 0.02),
    }

    # ---- E4: wear vs broken binary on source OOF ----
    s_mask = np.isin(src.y_true.to_numpy(dtype=int), (1, 4))
    S = X["source_oof"].loc[s_mask]
    yb = (S.y_true.to_numpy(dtype=int) == 4).astype(int)
    wb = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000,
                                                            class_weight="balanced", random_state=0)).fit(
        S[PCOLS].to_numpy(), yb)
    s_score = wb.predict_proba(S[PCOLS].to_numpy())[:, 1]

    # pick tau on source OOF: max recall subject to precision >= 0.95
    order = np.sort(s_score)
    best = {"tau": 1.0, "recall": 0.0, "precision": 1.0}
    for tau in np.quantile(s_score, np.linspace(0.05, 0.95, 37)):
        sel = s_score >= tau
        if not sel.any():
            continue
        prec = float(yb[sel].mean())
        rec = float(sel[yb == 1].mean())
        if prec >= 0.95 and rec > best["recall"]:
            best = {"tau": float(tau), "recall": rec, "precision": prec}

    wear_score = {s: wb.predict_proba(X[s][PCOLS].to_numpy())[:, 1] for s in X}
    e4 = {}
    for s in ("test", "test_ood"):
        f = frames[s]
        pred_route = route_pfault3(w_pred[s], p_prob[s].argmax(1))
        pred2 = pred_route.copy()
        apply_mask = pred_route == 1  # only where P/route says broken
        override = apply_mask & (wear_score[s] >= best["tau"])
        pred2[override] = 4
        m = metrics(f, pred2, w_pred[s], f"combo_we4_{s}")
        y = f.y_true.to_numpy(dtype=int)
        e4[s] = {
            **m,
            "override_count": int(override.sum()),
            "wear_fixed": int(((y[override] == 4)).sum()),
            "broken_harmed": int(((y[override] == 1)).sum()),
        }
    report["H"]["H4_wear_vs_broken"] = {
        "tau": best, "splits": e4,
        "pass": bool((e4["test_ood"]["wear_recall"] or 0) >= 0.80
                     and (e4["test_ood"]["wear_precision"] or 0) >= 0.95
                     and e4["test_ood"]["broken_harmed"] <= 2),
    }

    # ---- E5: combination with healthy veto ----
    combo = {}
    for s in ("test", "test_ood"):
        f = frames[s]
        base = w_pred[s]
        pred = route_pfault3(base, p_prob[s].argmax(1)).copy()
        veto = (score[s] > q95) & (pred == 3)   # healthy veto on root_crack predictions
        pred[veto] = 0
        wear_ov = (pred == 1) & (wear_score[s] >= best["tau"])
        pred[wear_ov] = 4
        combo[s] = {**metrics(f, pred, base, f"combo_{s}"),
                    "healthy_veto_count": int(veto.sum()),
                    "wear_override_count": int(wear_ov.sum())}
    h6_pass = bool(combo["test_ood"]["window_acc"] >= 0.85
                   and int(combo["test_ood"]["file_correct"].split("/")[0]) >= 9
                   and (combo["test_ood"]["wear_recall"] or 0) >= 0.80)
    report["H"]["H6_combo"] = {"splits": combo, "pass": h6_pass}

    # ---- write ----
    pd.DataFrame(rows + [h2["global"], h2["perfile"], e4["test"], e4["test_ood"],
                         combo["test"], combo["test_ood"]]).to_csv(out / "summary.csv", index=False)
    (out / "023_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nwritten -> {out}")


if __name__ == "__main__":
    main()
