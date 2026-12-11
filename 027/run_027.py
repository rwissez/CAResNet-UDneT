"""027-D/E physics specialization and calibrated hierarchical evaluation."""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "024"))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


physics = load("physics027", HERE / "physics_specialized.py")
fusion = load("fusion027", HERE / "hierarchical_fusion.py")
base = load("base024", ROOT / "024/routing_factorized.py")
decision = load("decision027_024", ROOT / "024/decision_024.py")
reference_p = load("reference021", ROOT / "021/train.py")


def columns(frame):
    col = sorted(c for c in frame if c.startswith(("ch0_", "ch1_")))
    if len(col) != 60:
        raise ValueError("expected 60 physical features")
    return col


def read_features(folder):
    frames = {s: pd.read_csv(folder / f"{s}.csv") for s in ("train", "calib", "test", "test_ood")}
    expected = {"train": (6000, 20), "calib": (1500, 5), "test": (1500, 5), "test_ood": (3000, 10)}
    for s, frame in frames.items():
        count, nfiles = expected[s]
        if len(frame) != count or frame.file.nunique() != nfiles or frame.sample_id.duplicated().any():
            raise ValueError(f"noncanonical {s} split")
    file_sets = [set(f.file) for f in frames.values()]
    if any(file_sets[i] & file_sets[j] for i in range(4) for j in range(i + 1, 4)):
        raise ValueError("file overlap across splits")
    return frames


def physical_run(frames, out):
    src = frames["train"]
    cols = columns(src)
    x = src[cols].to_numpy(dtype=float)
    y = src.y_true.to_numpy(dtype=int)
    speeds = sorted(src.speed.unique())
    if len(speeds) != 4:
        raise ValueError("source requires four speeds")
    n = len(src)
    oof_g, oof_gb = np.full(n, np.nan), np.full(n, np.nan)
    oof_q, oof_q2 = np.full((n, 3), np.nan), np.full((n, 3), np.nan)
    oof_p5 = np.full((n, 5), np.nan)
    for speed in speeds:
        held = src.speed.to_numpy() == speed
        fit = ~held
        coarse = physics.fit_coarse(x[fit], y[fit], balanced=False)
        coarse_bal = physics.fit_coarse(x[fit], y[fit], balanced=True)
        tooth = physics.fit_tooth3(x[fit], y[fit])
        stage2 = physics.fit_two_stage(x[fit], y[fit])
        m_p5 = reference_p.fit_p(src.loc[fit])
        oof_g[held] = coarse.predict_proba(physics.transform(x[held]))[:, 1]
        oof_gb[held] = coarse_bal.predict_proba(physics.transform(x[held]))[:, 1]
        oof_q[held] = tooth.predict_proba(physics.transform(x[held]))
        oof_q2[held] = physics.predict_two_stage(stage2, x[held])
        oof_p5[held] = m_p5.predict_proba(reference_p.physics_x(src.loc[held]))
    models = {
        "coarse": physics.fit_coarse(x, y, balanced=False),
        "coarse_bal": physics.fit_coarse(x, y, balanced=True),
        "tooth": physics.fit_tooth3(x, y),
        "two_stage": physics.fit_two_stage(x, y),
        "p5": reference_p.fit_p(src),
    }
    joblib.dump(models, out / "physics_models.joblib")
    result = {}
    d_rows = []
    for split, frame in frames.items():
        ys = frame.y_true.to_numpy(dtype=int)
        if split == "train":
            g, gb, q, q2, p5 = oof_g, oof_gb, oof_q, oof_q2, oof_p5
            sp_name = "source_oof"
        else:
            z = frame[cols].to_numpy(dtype=float)
            g = models["coarse"].predict_proba(physics.transform(z))[:, 1]
            gb = models["coarse_bal"].predict_proba(physics.transform(z))[:, 1]
            q = models["tooth"].predict_proba(physics.transform(z))
            q2 = physics.predict_two_stage(models["two_stage"], z)
            p5 = models["p5"].predict_proba(reference_p.physics_x(frame))
            sp_name = split
        g5 = np.clip(p5[:, 1] + p5[:, 2] + p5[:, 4], 1e-12, 1.0 - 1e-12)
        qt5 = p5[:, [1, 2, 4]] / np.clip(p5[:, [1, 2, 4]].sum(axis=1, keepdims=True), 1e-12, None)
        result[sp_name] = (g, gb, q, q2, g5, qt5)
        # 027-D physics specialization comparison (coarse + G1 tooth3)
        z_true = np.isin(ys, [1, 2, 4]).astype(int)
        m_g1 = z_true == 1
        y_g1 = ys[m_g1]
        tooth_labels = np.array([1, 2, 4])
        for cname, gc in (("D0_P5_restricted", g5), ("D1_Pcoarse_nat", g), ("D1_Pcoarse_bal", gb)):
            d_rows.append({
                "split": sp_name,
                "module": cname,
                "coarse_acc": round(float(((gc >= 0.5).astype(int) == z_true).mean()), 4),
                "coarse_nll": round(float(log_loss(z_true, np.column_stack([1 - gc, gc]), labels=[0, 1])), 4),
                "g1_to_g2_fn": int(((gc < 0.5) & (z_true == 1)).sum()),
                "g2_to_g1_fp": int(((gc >= 0.5) & (z_true == 0)).sum()),
            })
        for tname, qt in (("D0_P5_tooth3", qt5), ("D1_Ptooth3", q), ("D2_twostage", q2)):
            pred_t = tooth_labels[qt[m_g1].argmax(axis=1)]
            d_rows.append({
                "split": sp_name,
                "module": tname,
                "g1_acc": round(float((pred_t == y_g1).mean()), 4),
                "g1_macro_f1": round(float(f1_score(y_g1, pred_t, labels=[1, 2, 4], average="macro")), 4),
                "wear_recall": round(float((pred_t[y_g1 == 4] == 4).mean()), 4),
                "broken_recall": round(float((pred_t[y_g1 == 1] == 1).mean()), 4),
                "wear_precision": round(float((y_g1[pred_t == 4] == 4).mean()), 4) if (pred_t == 4).any() else None,
            })
    pd.DataFrame(d_rows).to_csv(out / "D_physics_comparison.csv", index=False)
    for split, (g, gb, q, q2, g5, qt5) in result.items():
        np.savez_compressed(out / f"physics_{split}.npz", g1=g, g1_bal=gb, q_tooth=q, q_two_stage=q2, g1_p5=g5, q_tooth_p5=qt5)
    return result


def load_wave(folder, split, frame):
    path = folder / f"{split}.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    wave = pd.read_csv(path)
    if wave.sample_id.duplicated().any() or len(wave) != len(frame):
        raise ValueError(f"wave/physics row alignment failed: {split}")
    aligned = frame[["sample_id", "file", "y_true"]].merge(
        wave[["sample_id", "file", "y_true", "p_healthy", "p_root_crack"]],
        on="sample_id", how="left", validate="one_to_one", suffixes=("_phys", "_wave"))
    if len(aligned) != len(frame) or aligned[["p_healthy", "p_root_crack"]].isna().any().any() or not (aligned.file_phys == aligned.file_wave).all() or not (aligned.y_true_phys == aligned.y_true_wave).all():
        raise ValueError(f"wave/physics sample or label mismatch: {split}")
    return aligned[["p_healthy", "p_root_crack"]].to_numpy(dtype=float)


def reference_branch_probs(frames):
    """Read frozen 015 W outputs and fit 021 P strictly on source/LOSO."""
    src = frames["train"]
    source_w = {}
    for k in range(4):
        item = __import__("torch").load(ROOT / f"015/b/outputs_40/pipeline/oof/fold_{k}/held_stream.pt",
                                        map_location="cpu", weights_only=False)
        ids = item["meta"].sample_id.to_numpy()
        probs = __import__("torch").softmax(item["base_logits"], dim=1).numpy()
        source_w.update(zip(ids, probs))
    if set(source_w) != set(src.sample_id):
        raise ValueError("reference W OOF sample mismatch")
    w = {"source_oof": np.stack([source_w[s] for s in src.sample_id])}
    for split in ("calib", "test", "test_ood"):
        csv_df = pd.read_csv(ROOT / f"015/b/outputs_40/pipeline/A/{split}.csv")
        ids = csv_df["sample_id"].astype(str).to_numpy()
        target_ids = frames[split].sample_id.astype(str).to_numpy()
        if len(np.unique(ids)) != len(ids) or set(ids) != set(target_ids):
            raise ValueError(f"reference W sample mismatch: {split}")
        aligned_csv = csv_df.set_index(csv_df["sample_id"].astype(str)).loc[target_ids].reset_index(drop=True)
        if not np.array_equal(aligned_csv["y_true"].to_numpy(dtype=int), frames[split].y_true.to_numpy(dtype=int)):
            raise ValueError(f"reference W label mismatch: {split}")
        if not np.array_equal(aligned_csv["file"].astype(str).to_numpy(), frames[split].file.astype(str).to_numpy()):
            raise ValueError(f"reference W file mismatch: {split}")
        w[split] = reference_p.w_prob(aligned_csv)
    p = {"source_oof": np.zeros((len(src), 5))}
    for speed in sorted(src.speed.unique()):
        held = src.speed.to_numpy() == speed
        model = reference_p.fit_p(src.loc[~held])
        p["source_oof"][held] = model.predict_proba(reference_p.physics_x(src.loc[held]))
    full = reference_p.fit_p(src)
    for split in ("calib", "test", "test_ood"):
        p[split] = full.predict_proba(reference_p.physics_x(frames[split]))
    return w, p


def metric(y, p, files):
    pred = p.argmax(1)
    record = []
    for file in pd.unique(files):
        sel = files == file
        record.append(int(p[sel].mean(0).argmax() == y[sel][0]))
    scores = 1 - p.max(1)
    wrong = (pred != y).astype(int)
    ranking = np.argsort(scores)
    risk_rows = []
    for coverage in (.6, .7, .8, .9, 1.0):
        n = max(1, int(np.ceil(coverage * len(y))))
        risk_rows.append({"coverage": coverage, "accepted": n, "selective_risk": float(wrong[ranking[:n]].mean())})
    detail = base.compute_metrics(y, p, pred, files, pred, n_boot=200)
    return {**detail, "accuracy": detail["window_acc"],
            "class_precision": {str(i): float((y[pred == i] == i).mean()) if (pred == i).any() else None for i in range(5)},
            "class_recall": {str(i): float((pred[y == i] == i).mean()) if (y == i).any() else None for i in range(5)},
            "record_correct": int(sum(record)), "record_total": len(record),
            "error_auroc": float(roc_auc_score(wrong, scores)) if np.unique(wrong).size == 2 else None,
            "error_aupr": float(average_precision_score(wrong, scores)) if wrong.any() else None,
            "selective_risk": risk_rows,
            "confusion": confusion_matrix(y, pred, labels=range(5)).tolist()}


def group2_selection(path: Path):
    f = pd.read_csv(path)
    mask = f.y_true.isin([0, 3]).to_numpy()
    y = (f.y_true.to_numpy()[mask] == 3).astype(int)
    p = f.loc[mask, ["p_healthy", "p_root_crack"]].to_numpy(dtype=float)
    p = np.clip(p, 1e-12, 1.0)
    p /= p.sum(axis=1, keepdims=True)
    return {"nll": float(log_loss(y, p, labels=[0, 1])),
            "macro_f1": float(f1_score(y, p.argmax(1), average="macro", zero_division=0)),
            "files": int(f.loc[mask, "file"].nunique())}


def run_wave_candidates(a, winner):
    candidates = ([('B_last', 1.0), ('B_full', 1.0)] if a.stage == 'B' else
                  [('C', v) for v in (.5, 1.0, 2.0)] if a.stage == 'C' else
                  [('B_last', 1.0), ('B_full', 1.0)] + [('C', v) for v in (.5, 1.0, 2.0)])
    results = []
    for strategy, weight in candidates:
        tag = strategy if strategy != 'C' else f'C_lambda_{weight:g}'
        folder = a.output / tag
        oof = folder / 'source_oof.csv'
        if not oof.exists():
            subprocess.run([sys.executable, str(HERE / 'finetune_waveform.py'), '--strategy', strategy,
                            '--head', winner, '--output', str(folder), '--epochs', str(a.epochs_bc),
                            '--device', a.device, '--mtl-weight', str(weight), '--mode', 'oof',
                            '--a-dir', str(a.output / 'A')] + (['--max-steps', str(a.max_steps)] if a.max_steps else []), check=True)
        results.append({'tag': tag, 'strategy': strategy, 'lambda': weight, **group2_selection(oof)})
    for family in ('B', 'C'):
        family_rows = [r for r in results if r['strategy'].startswith(family)]
        if not family_rows:
            continue
        best = min(family_rows, key=lambda r: (r['nll'], -r['macro_f1']))
        (a.output / f'{family}_selection.json').write_text(json.dumps(best, indent=2), encoding='utf-8')
        folder = a.output / best['tag']
        if not (folder / 'full.pt').exists():
            subprocess.run([sys.executable, str(HERE / 'finetune_waveform.py'), '--strategy', best['strategy'],
                            '--head', winner, '--output', str(folder), '--epochs', str(a.epochs_bc),
                            '--device', a.device, '--mtl-weight', str(best['lambda']), '--mode', 'full',
                            '--a-dir', str(a.output / 'A')] + (['--max-steps', str(a.max_steps)] if a.max_steps else []), check=True)
    pd.DataFrame(results).to_csv(a.output / 'waveform_selection.csv', index=False)


def _df_to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False, name=None)]
    return "\n".join([header, sep, *rows])


def evaluate(frames, physical, wave_sources: dict[str, Path], out: Path):
    nw024 = load("nested_wear024_027", ROOT / "024/nested_wear.py")
    split_frames = {"source_oof": frames["train"], **{s: frames[s] for s in ("calib", "test", "test_ood")}}
    ref_w, ref_p = reference_branch_probs(frames)

    # Frozen 024/E2 and 024/E2b baselines on exact same windows
    ycal = frames["calib"].y_true.to_numpy(dtype=int)
    src_e1 = frames["train"].copy()
    tp_cal = reference_p.temperature(ref_p["calib"], ycal)
    src_e1["p_pred"] = reference_p.calibrate(ref_p["source_oof"], tp_cal).argmax(1)
    wb_full, wb_cols, _, oof_e1, _ = nw024.fit_deploy_wear_model(src_e1, gate_col="p_pred", base_col="p_pred")
    oof_wmap = dict(zip(oof_e1["sample_id"], oof_e1["wear_score"]))
    wear_scores = {"source_oof": np.array([oof_wmap[s] for s in frames["train"].sample_id], dtype=float)}
    for sp in ("calib", "test", "test_ood"):
        wear_scores[sp] = nw024.predict(wb_full, frames[sp], wb_cols)

    raw: dict[str, dict[str, np.ndarray]] = {sp: {} for sp in split_frames}
    meta_map: dict[str, dict] = {}
    for sp in split_frames:
        raw[sp]["024_E2"] = base.factorized_posterior(ref_w[sp], ref_p[sp])
        raw[sp]["024_E2b"] = base.factorized_posterior(ref_w[sp], ref_p[sp], q_wear=wear_scores[sp])
    meta_map["024_E2"] = {"wave_tag": "015_W", "routing": "factorized"}
    meta_map["024_E2b"] = {"wave_tag": "015_W", "routing": "factorized_wb"}

    coarse_rows = []
    for wtag, wave_dir in wave_sources.items():
        for sp, (g, gb, q, q2, g5, qt5) in physical.items():
            frame = split_frames[sp]
            w = load_wave(wave_dir, sp, frame)
            w = np.clip(w, 1e-12, 1.0)
            w /= w.sum(axis=1, keepdims=True)
            if wtag == next(iter(wave_sources)):
                raw[sp][f"E_D0_soft_{wtag}"] = fusion.fuse_soft(g5, qt5, w)
                meta_map[f"E_D0_soft_{wtag}"] = {"wave_tag": wtag, "routing": "soft_D0"}
            raw[sp][f"E_D1_soft_{wtag}"] = fusion.fuse_soft(g, q, w)
            raw[sp][f"E_D1_hard_{wtag}"] = fusion.fuse_hard(g, q, w)
            raw[sp][f"E_D2_soft_{wtag}"] = fusion.fuse_soft(g, q2, w)
            meta_map[f"E_D1_soft_{wtag}"] = {"wave_tag": wtag, "routing": "soft_D1"}
            meta_map[f"E_D1_hard_{wtag}"] = {"wave_tag": wtag, "routing": "hard_D1"}
            meta_map[f"E_D2_soft_{wtag}"] = {"wave_tag": wtag, "routing": "soft_D2"}
            ys = frame.y_true.to_numpy(dtype=int)
            audit_d1 = fusion.coarse_error_propagation_audit(ys, g, raw[sp][f"E_D1_soft_{wtag}"], raw[sp][f"E_D1_hard_{wtag}"])
            coarse_rows.append({"wave_tag": wtag, "split": sp, **audit_d1})

    rows = []
    risk_rows = []
    decisions = {}
    for name in raw["calib"]:
        temp = base.fit_post_temperature(raw["calib"][name], ycal)
        calibrated = {}
        for split in split_frames:
            frame = split_frames[split]
            p = base.apply_temperature(raw[split][name], temp)
            calibrated[split] = p
            g1_pre = float(raw[split][name][:, [1, 2, 4]].sum(axis=1).mean())
            g1_post = float(p[:, [1, 2, 4]].sum(axis=1).mean())
            m = metric(frame.y_true.to_numpy(dtype=int), p, frame.file.to_numpy())
            rows.append({
                "model": name,
                "split": split,
                "temperature": round(float(temp), 4),
                "g1_mass_preT": round(g1_pre, 4),
                "g1_mass_postT": round(g1_post, 4),
                **m,
            })
            risk_rows.extend({"model": name, "split": split, **r} for r in m["selective_risk"])
            np.savez_compressed(out / f"{name}_{split}.npz", probability=p, sample_id=frame.sample_id.to_numpy())
        dec = decision.evaluate_record_decisions(split_frames, calibrated, ref_w, ref_p,
                                                 split_frames, columns(frames["train"]), route_name=name)
        decisions[name] = {"summary": dec["summary"], "calibration": dec["calibration"], "gates": dec["gates"]}
        dec["records_df"].to_csv(out / f"{name}_records.csv", index=False)
        dec["risk_coverage_df"].to_csv(out / f"{name}_record_risk_coverage.csv", index=False)

    pd.DataFrame(coarse_rows).to_csv(out / "coarse_audit.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    comp_df = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, (dict, list))} for r in rows])
    comp_df.to_csv(out / "comparison.csv", index=False)
    pd.DataFrame(risk_rows).to_csv(out / "risk_coverage.csv", index=False)
    (out / "decision_metrics.json").write_text(json.dumps(decisions, indent=2), encoding="utf-8")

    # Readable summary markdown
    d_phys_df = pd.read_csv(out / "D_physics_comparison.csv")
    c_aud_df = pd.read_csv(out / "coarse_audit.csv")
    lines = [
        "# 027 正式实验结果总览（`RESULTS.md`）",
        "",
        f"> **协议**：40 文件 × 300 窗 = 12,000 窗（`train=20`, `calib=5`, `test=5`, 探索性 `test_ood=10`）。评估波形分支：`{', '.join(f'{k}: {v}' for k, v in wave_sources.items())}`。`test` 与 `test_ood` 仅用于只读评价。",
        "",
        "## 1. 027-D 物理分支专项比较 (`D0` vs `D1` vs `D2`)",
        "",
        _df_to_markdown(d_phys_df),
        "",
        "## 2. 027-E 全链路五分类与基线对照（含 `024/E2`, `024/E2b`）",
        "",
        _df_to_markdown(comp_df[["split", "model", "window_acc", "macro_f1", "file_vote_correct", "file_prob_correct",
                                "healthy_recall", "broken_recall", "missing_tooth_recall", "root_crack_recall",
                                "wear_recall", "wear_precision", "broken_harm", "ece", "nll", "temperature",
                                "g1_mass_preT", "g1_mass_postT"]]),
        "",
        "## 3. 粗分类误差传播审计 (`Soft` vs `Hard`)",
        "",
        _df_to_markdown(c_aud_df),
        "",
        "## 4. 记录级智能体决策汇总 (`test` & 探索性 `test_ood`)",
        "",
    ]
    rec_lines = []
    for mname, rep in decisions.items():
        for sp in ("test", "test_ood"):
            sm = rep["summary"][sp]
            for pol in ("policy_cost_conf", "policy_maxp_rule"):
                ps = sm[pol]
                rec_lines.append({
                    "model": mname, "split": sp, "policy": pol,
                    "rec_acc_B": sm["record_acc_schemeB"],
                    "coverage": ps["coverage"], "n_accepted": ps["n_accepted"],
                    "n_errors": ps["n_errors"], "sel_risk": ps["selective_risk"],
                    "policy_cost": ps["policy_cost"],
                })
    lines.append(_df_to_markdown(pd.DataFrame(rec_lines)))
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _discover_wave_sources(a) -> dict[str, Path]:
    if a.stage == "E" and str(a.wave) != str(HERE / "outputs/run_300win/A"):
        return {"W_custom": a.wave}
    sources = {}
    if (a.output / "A" / "calib.csv").exists():
        sources["W_A"] = a.output / "A"
    for fam in ("B", "C"):
        sel_p = a.output / f"{fam}_selection.json"
        if sel_p.exists():
            tag = json.loads(sel_p.read_text(encoding="utf-8"))["tag"]
            if (a.output / tag / "calib.csv").exists():
                sources[f"W_{tag}"] = a.output / tag
    if not sources:
        sources["W_A"] = a.wave
    return sources


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["A", "B", "C", "D", "E", "all"], required=True)
    p.add_argument("--features", type=Path, default=ROOT / "024/outputs/features_300")
    p.add_argument("--wave", type=Path, default=HERE / "outputs/run_300win/A")
    p.add_argument("--output", type=Path, default=HERE / "outputs/run_300win")
    p.add_argument("--device", default="cuda")
    p.add_argument("--epochs-a", type=int, default=40)
    p.add_argument("--epochs-bc", type=int, default=20)
    p.add_argument("--max-steps", type=int, help="smoke only; do not use for formal training")
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    if a.stage in {"A", "all"}:
        subprocess.run([sys.executable, str(HERE / "train_waveform.py"), "--output", str(a.output / "A"),
                        "--epochs", str(a.epochs_a), "--device", a.device] +
                       (["--max-steps", str(a.max_steps)] if a.max_steps else []), check=True)
    if a.stage in {"B", "C", "all"}:
        selection = a.output / "A/selection.json"
        if not selection.exists():
            raise FileNotFoundError("027-A selection required before B/C")
        winner = json.loads(selection.read_text(encoding="utf-8"))["winner"]
        run_wave_candidates(a, winner)
    if a.stage in {"A", "B", "C"}:
        return
    frames = read_features(a.features)
    physical = physical_run(frames, a.output)
    if a.stage != "D":
        wave_sources = _discover_wave_sources(a)
        evaluate(frames, physical, wave_sources, a.output)


if __name__ == "__main__":
    main()
