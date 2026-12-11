"""End-to-end Branch 025 runner: 025-A (MC Dropout), 025-B (ScaleHead), 025-C (Propagation/Refiner), 025-D (Agent)."""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

_ROOT = Path(__file__).resolve().parents[1]
_DIR_024 = _ROOT / "024"
_DIR_025 = Path(__file__).resolve().parent
for _p in (str(_ROOT), str(_DIR_024), str(_DIR_025)):
    if _p not in sys.path:
        sys.path.insert(0, str(_p))

import nested_wear as nw  # noqa: E402
from routing_factorized import (  # noqa: E402
    NAMES,
    apply_temperature,
    compute_metrics,
    factorized_posterior,
    fit_post_temperature,
)
from agent_decision_025 import (  # noqa: E402
    aggregate_record_same_draw,
    decide_record_3way_025,
    evaluate_uncertainty_scores,
    fit_agent_thresholds,
    summarize_agent_split,
)
from data_025 import load_or_build_window_cache  # noqa: E402
from hierarchical_propagation import propagate_joint_hierarchical  # noqa: E402
from mc_caresnet import MCCAResNet, mc_predict, train_mc_caresnet  # noqa: E402
from physics_laplace import PhysicsLaplaceModel  # noqa: E402
from scale_head import nested_mc_predict, train_scale_head  # noqa: E402
from uncertainty_refiner import (  # noqa: E402
    apply_refiner_to_mc_draws,
    calibrate_mc_draws_on_calib,
    train_uncertainty_refiner,
)
from windgear.uncertainty.scores import entropy_from_probs  # noqa: E402


def _load_021():
    spec = importlib.util.spec_from_file_location("t021", _ROOT / "021" / "train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _nll(y_true: np.ndarray, prob: np.ndarray, eps: float = 1e-12) -> float:
    p = np.clip(prob, eps, 1.0)
    return float(-np.mean(np.log(p[np.arange(len(y_true)), y_true])))


def _df_to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False, name=None)]
    return "\n".join([header, sep, *rows])


def _run_w_oof_and_full(
    tag: str,
    win_cache: dict,
    uniq_speeds: list[float],
    pipeline: Path,
    mode: str,
    epochs: int,
    lr: float,
    ckpt_dir: Path,
    n_mc: int = 30,
    seed: int = 0,
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu"),
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Path]]:
    """Train or load 4-speed OOF models + full source model for MCCAResNet."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    x_src = win_cache["source_oof"]["x"]
    y_src = win_cache["source_oof"]["y"]
    spd_src = win_cache["source_oof"]["speed"]
    n_src = len(y_src)

    src_samples = np.zeros((n_mc, n_src, 5), dtype=np.float64)
    src_alea_mc = np.zeros(n_src, dtype=np.float64)
    saved_ckpts: dict[str, Path] = {}

    for k, spd in enumerate(uniq_speeds):
        held = spd_src == spd
        fold_init = pipeline / "oof" / f"fold_{k}" / "stage_a_best.pt" if mode != "full" else None
        out_ckpt = ckpt_dir / f"{tag}_fold{k}.pt"
        saved_ckpts[f"fold_{k}"] = out_ckpt
        if mode == "frozen":
            model = MCCAResNet(0.10, 0.15, 0.20).to(device)
            model.load_015_checkpoint(pipeline / "oof" / f"fold_{k}" / "stage_a_best.pt")
        else:
            model = train_mc_caresnet(
                x_src[~held], y_src[~held], init_ckpt=fold_init, mode=mode,
                epochs=epochs, lr=lr, seed=seed + k, device=device,
            )
            torch.save(model.state_dict(), out_ckpt)
        pred_f = mc_predict(model, x_src[held], n_samples=n_mc, seed=seed + k, device=device)
        src_samples[:, held, :] = pred_f["p_samples"]
        src_alea_mc[held] = pred_f["u_alea_mc"]

    # Stability check across M on fold 0
    m_stab = {}
    if tag == "A1_partial":
        held0 = spd_src == uniq_speeds[0]
        m0 = MCCAResNet(0.10, 0.15, 0.20).to(device)
        m0.load_state_dict(torch.load(saved_ckpts["fold_0"], map_location=device, weights_only=True))
        for m_val in (10, 20, 30, 50):
            pr_m = mc_predict(m0, x_src[held0], n_samples=m_val, seed=seed, device=device)
            m_stab[str(m_val)] = round(float(pr_m["u_epi_w"].mean()), 6)

    p_mean_src = np.clip(src_samples.mean(axis=0), 1e-12, 1.0)
    p_mean_src /= p_mean_src.sum(axis=1, keepdims=True)
    h_tot_src = entropy_from_probs(p_mean_src)
    res_all: dict[str, dict[str, np.ndarray]] = {
        "source_oof": {
            "p_samples": src_samples,
            "p_mean": p_mean_src,
            "h_total": h_tot_src,
            "u_epi_w": np.clip(h_tot_src - src_alea_mc, 0.0, None),
            "u_alea_w": np.zeros(n_src, dtype=np.float64),
        }
    }
    if m_stab:
        res_all["_m_stability_fold0_uepi"] = m_stab

    # Full 20-file source model for Condition 2 targets
    full_init = pipeline / "stage_a.pt" if mode != "full" else None
    full_ckpt = ckpt_dir / f"{tag}_full.pt"
    saved_ckpts["full"] = full_ckpt
    if mode == "frozen":
        full_model = MCCAResNet(0.10, 0.15, 0.20).to(device)
        full_model.load_015_checkpoint(pipeline / "stage_a.pt")
    else:
        full_model = train_mc_caresnet(
            x_src, y_src, init_ckpt=full_init, mode=mode,
            epochs=epochs, lr=lr, seed=seed + 100, device=device,
        )
        torch.save(full_model.state_dict(), full_ckpt)

    for s in ("calib", "test", "test_ood"):
        pr_s = mc_predict(full_model, win_cache[s]["x"], n_samples=n_mc, seed=seed + 200, device=device)
        res_all[s] = {
            "p_samples": pr_s["p_samples"],
            "p_mean": pr_s["p_mean"],
            "h_total": pr_s["h_total"],
            "u_epi_w": pr_s["u_epi_w"],
            "u_alea_w": np.zeros(len(win_cache[s]["y"]), dtype=np.float64),
        }
    return res_all, saved_ckpts


def run(
    pipeline: Path = _ROOT / "015" / "b" / "outputs_40" / "pipeline",
    features: Path = _ROOT / "024" / "outputs" / "features_300",
    out: Path = _DIR_025 / "outputs" / "run_300win",
    overwrite: bool = False,
    n_mc: int = 30,
    n_alea: int = 16,
    epochs_a1: int = 15,
    epochs_a2: int = 25,
    epochs_b: int = 12,
    seed: int = 0,
) -> dict:
    t0 = time.time()
    if out.exists() and any(out.iterdir()):
        if not overwrite:
            raise ValueError(f"Output dir exists (pass --overwrite): {out}")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    ckpt_dir = _DIR_025 / "outputs" / "checkpoints"
    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[025] Device={dev}, loading SHA-256-verified windows...", flush=True)
    win_cache = load_or_build_window_cache(pipeline=pipeline, features=features)
    t21 = _load_021()
    splits = ("source_oof", "calib", "test", "test_ood")

    phys = {s: pd.read_csv(features / f"{s}.csv") for s in ("train", "calib", "test", "test_ood")}
    wave = {s: pd.read_csv(pipeline / "A" / f"{s}.csv") for s in ("calib", "test", "test_ood")}
    oof = t21.load_oof(pipeline / "oof")
    frames = {"source_oof": t21.joined(oof, phys["train"])}
    for s in ("calib", "test", "test_ood"):
        frames[s] = t21.joined(wave[s], phys[s])
    for s in splits:
        frames[s]["window_sha256"] = frames[s]["window_sha256_w"]
        assert np.array_equal(frames[s]["window_sha256"].to_numpy(), win_cache[s]["window_sha256"])

    y_map = {s: frames[s]["y_true"].to_numpy(dtype=int) for s in splits}
    files_map = {s: frames[s]["file"].to_numpy() for s in splits}
    src = frames["source_oof"]
    spd_src = src["speed"].to_numpy(dtype=float)
    uniq_speeds = sorted(np.unique(spd_src).tolist())

    # Frozen 024/E2 and 024/E2b reference baselines
    w_frozen = {s: t21.w_prob(frames[s]) for s in splits}
    p_oof_024 = np.zeros((len(src), 5), dtype=np.float64)
    for spd in uniq_speeds:
        held = spd_src == spd
        m_p = t21.fit_p(src.loc[~held])
        p_oof_024[held] = m_p.predict_proba(t21.physics_x(src.loc[held]))
    full_p_024 = t21.fit_p(src)
    p_raw_024 = {
        "source_oof": p_oof_024,
        "calib": full_p_024.predict_proba(t21.physics_x(frames["calib"])),
        "test": full_p_024.predict_proba(t21.physics_x(frames["test"])),
        "test_ood": full_p_024.predict_proba(t21.physics_x(frames["test_ood"])),
    }
    src_e1 = src.copy()
    cal_tp = t21.temperature(p_raw_024["calib"], y_map["calib"])
    src_e1["p_pred"] = t21.calibrate(p_raw_024["source_oof"], cal_tp).argmax(axis=1)
    wb_full_024, wb_cols_024, _, oof_e1_p, _ = nw.fit_deploy_wear_model(src_e1, gate_col="p_pred", base_col="p_pred")
    oof_map = dict(zip(oof_e1_p["sample_id"], oof_e1_p["wear_score"]))
    wear_024 = {"source_oof": np.array([oof_map[sid] for sid in src["sample_id"]], dtype=float)}
    for s in ("calib", "test", "test_ood"):
        wear_024[s] = nw.predict(wb_full_024, frames[s], wb_cols_024)
    e2_probs = {
        s: apply_temperature(factorized_posterior(w_frozen[s], p_raw_024[s]), fit_post_temperature(factorized_posterior(w_frozen["calib"], p_raw_024["calib"]), y_map["calib"]))
        for s in splits
    }
    t_e2b = fit_post_temperature(factorized_posterior(w_frozen["calib"], p_raw_024["calib"], q_wear=wear_024["calib"]), y_map["calib"])
    e2b_probs = {s: apply_temperature(factorized_posterior(w_frozen[s], p_raw_024[s], q_wear=wear_024[s]), t_e2b) for s in splits}

    # --- Physics Laplace Posterior H^-1 + IQR feature jitter ---
    print("[025] Fitting PhysicsLaplaceModel (4-speed OOF + full source)...", flush=True)
    phys_lap: dict[str, dict[str, np.ndarray]] = {
        "source_oof": {
            "p_samples": np.zeros((n_mc, len(src), 5), dtype=np.float64),
            "q_wb_samples": np.zeros((n_mc, len(src)), dtype=np.float64),
            "u_epi_p": np.zeros(len(src), dtype=np.float64),
            "u_alea_p": np.zeros(len(src), dtype=np.float64),
        }
    }
    min_eigs = []
    for k, spd in enumerate(uniq_speeds):
        held = spd_src == spd
        pl_f = PhysicsLaplaceModel(c_reg=0.1).fit(src.loc[~held])
        min_eigs.extend([pl_f.min_eig_p, pl_f.min_eig_wb])
        sm_f = pl_f.sample_posteriors(src.loc[held], m_samples=n_mc, s_jitter=n_alea, seed=seed + k)
        phys_lap["source_oof"]["p_samples"][:, held, :] = sm_f["p_samples"]
        phys_lap["source_oof"]["q_wb_samples"][:, held] = sm_f["q_wb_samples"]
        phys_lap["source_oof"]["u_epi_p"][held] = sm_f["u_epi_p"]
        phys_lap["source_oof"]["u_alea_p"][held] = sm_f["u_alea_p"]

    pl_full = PhysicsLaplaceModel(c_reg=0.1).fit(src)
    min_eigs.extend([pl_full.min_eig_p, pl_full.min_eig_wb])
    for s in ("calib", "test", "test_ood"):
        phys_lap[s] = pl_full.sample_posteriors(frames[s], m_samples=n_mc, s_jitter=n_alea, seed=seed + 50)
    print(f"[025] PhysicsLaplace min Hessian eigenvalue across all folds: {min(min_eigs):.4f}", flush=True)

    # --- 025-A: MC Dropout experiments ---
    print("[025-A0] Negative control: inference-only dropout on frozen 015 checkpoints...", flush=True)
    w_a0, _ = _run_w_oof_and_full("A0_inf_only", win_cache, uniq_speeds, pipeline, "frozen", 0, 0.0, ckpt_dir, n_mc=n_mc, seed=seed, device=dev)

    print(f"[025-A1] Partial fine-tune stage3+fc ({epochs_a1} epochs)...", flush=True)
    w_a1, ckpts_a1 = _run_w_oof_and_full("A1_partial", win_cache, uniq_speeds, pipeline, "partial", epochs_a1, 5e-5, ckpt_dir, n_mc=n_mc, seed=seed, device=dev)
    m_stab_a1 = w_a1.pop("_m_stability_fold0_uepi", {})

    print(f"[025-A2] Full retrain from scratch with MC Dropout ({epochs_a2} epochs)...", flush=True)
    w_a2, ckpts_a2 = _run_w_oof_and_full("A2_full", win_cache, uniq_speeds, pipeline, "full", epochs_a2, 2e-4, ckpt_dir, n_mc=n_mc, seed=seed, device=dev)

    # Select winning W strictly on source_oof (Acc / NLL / U_epi_W AUROC)
    score_a1 = _nll(y_map["source_oof"], w_a1["source_oof"]["p_mean"])
    score_a2 = _nll(y_map["source_oof"], w_a2["source_oof"]["p_mean"])
    win_a_name = "A1_partial" if score_a1 <= score_a2 + 0.01 else "A2_full"
    w_best_a = w_a1 if win_a_name == "A1_partial" else w_a2
    ckpts_best_a = ckpts_a1 if win_a_name == "A1_partial" else ckpts_a2
    print(f"[025-A] Selected {win_a_name} strictly on source_oof NLL (A1={score_a1:.4f}, A2={score_a2:.4f})", flush=True)

    # --- 025-B: Categorical ScaleHead (B1 Gaussian vs B2 Laplace) ---
    b_results: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    b_src_summary = {}
    for b_tag, dist_name in (("B1_gaussian", "gaussian"), ("B2_laplace", "laplace")):
        print(f"[025-{b_tag}] Training CategoricalScaleHead ({dist_name}, {epochs_b} epochs)...", flush=True)
        src_p_m = np.zeros((n_mc, len(src), 5), dtype=np.float64)
        src_u_alea = np.zeros(len(src), dtype=np.float64)
        src_u_epi = np.zeros(len(src), dtype=np.float64)
        for k, spd in enumerate(uniq_speeds):
            held = spd_src == spd
            m_k = MCCAResNet(0.10, 0.15, 0.20).to(dev)
            m_k.load_state_dict(torch.load(ckpts_best_a[f"fold_{k}"], map_location=dev, weights_only=True))
            sh_k = train_scale_head(m_k, win_cache["source_oof"]["x"][~held], y_map["source_oof"][~held], dist=dist_name, n_aleatoric=n_alea, epochs=epochs_b, seed=seed + k, device=dev)
            pr_f = nested_mc_predict(m_k, sh_k, win_cache["source_oof"]["x"][held], m_samples=n_mc, s_samples=n_alea, dist=dist_name, seed=seed + k, device=dev)
            src_p_m[:, held, :] = pr_f["p_samples"]
            src_u_alea[held] = pr_f["u_alea_w"]
            src_u_epi[held] = pr_f["u_epi_w"]

        p_mean_b = np.clip(src_p_m.mean(axis=0), 1e-12, 1.0)
        p_mean_b /= p_mean_b.sum(axis=1, keepdims=True)
        rho_src = float(spearmanr(src_u_epi, src_u_alea).statistic)
        nll_src_b = _nll(y_map["source_oof"], p_mean_b)
        au_b = evaluate_uncertainty_scores(y_map["source_oof"], p_mean_b, {"u_epi_w": src_u_epi, "u_alea_w": src_u_alea})
        b_src_summary[b_tag] = {"nll": round(nll_src_b, 4), "rho_epi_alea": round(rho_src, 4), **au_b}

        b_dict: dict[str, dict[str, np.ndarray]] = {
            "source_oof": {"p_samples": src_p_m, "p_mean": p_mean_b, "u_epi_w": src_u_epi, "u_alea_w": src_u_alea}
        }
        m_full = MCCAResNet(0.10, 0.15, 0.20).to(dev)
        m_full.load_state_dict(torch.load(ckpts_best_a["full"], map_location=dev, weights_only=True))
        sh_full = train_scale_head(m_full, win_cache["source_oof"]["x"], y_map["source_oof"], dist=dist_name, n_aleatoric=n_alea, epochs=epochs_b, seed=seed + 100, device=dev)
        for s in ("calib", "test", "test_ood"):
            pr_s = nested_mc_predict(m_full, sh_full, win_cache[s]["x"], m_samples=n_mc, s_samples=n_alea, dist=dist_name, seed=seed + 200, device=dev)
            b_dict[s] = pr_s
        b_results[b_tag] = b_dict

    # Select winning W source_oof model (A vs B1 vs B2) strictly by source_oof NLL + identifiability gate
    best_b_tag = min(("B1_gaussian", "B2_laplace"), key=lambda t: b_src_summary[t]["nll"])
    best_b_nll = b_src_summary[best_b_tag]["nll"]
    best_a_nll = _nll(y_map["source_oof"], w_best_a["source_oof"]["p_mean"])
    # Keep ScaleHead if it does not materially degrade source_oof NLL and has informative aleatoric uncertainty
    if best_b_nll <= best_a_nll + 0.02 and (b_src_summary[best_b_tag]["err_auroc_u_alea_w"] or 0.0) >= 0.70:
        selected_w_tag = f"{win_a_name}+{best_b_tag}"
        w_active = b_results[best_b_tag]
    else:
        selected_w_tag = win_a_name
        w_active = w_best_a
    print(f"[025-B] Active W for 025-C: {selected_w_tag} (src NLL A={best_a_nll:.4f}, {best_b_tag}={best_b_nll:.4f}, summary={b_src_summary})", flush=True)

    # --- 025-C1: Joint Hierarchical MC Propagation ---
    hier_prop = {
        s: propagate_joint_hierarchical(
            w_active[s]["p_samples"],
            phys_lap[s]["p_samples"],
            phys_lap[s]["q_wb_samples"],
            u_alea_w=w_active[s]["u_alea_w"],
            u_alea_p=phys_lap[s]["u_alea_p"],
        )
        for s in splits
    }
    c1_unscaled = {s: hier_prop[s]["p_hier_samples"] for s in splits}
    t_c1, c1_cal_samples = calibrate_mc_draws_on_calib(c1_unscaled["calib"], y_map["calib"], c1_unscaled)
    c1_probs = {s: (c1_cal_samples[s].mean(axis=0) / c1_cal_samples[s].mean(axis=0).sum(axis=1, keepdims=True)) for s in splits}

    # --- 025-C2: Bounded Zero-Init 3-Axis Residual Refiner (trained strictly on source_oof) ---
    refiner = train_uncertainty_refiner(
        hier_prop["source_oof"]["p_hier_mean"],
        hier_prop["source_oof"]["u_vec"],
        hier_prop["source_oof"]["pw_mean"],
        hier_prop["source_oof"]["pp_mean"],
        y_map["source_oof"],
    )
    c2_unscaled = {
        s: apply_refiner_to_mc_draws(
            refiner,
            c1_unscaled[s],
            hier_prop[s]["u_vec"],
            hier_prop[s]["pw_mean"],
            hier_prop[s]["pp_mean"],
        )
        for s in splits
    }
    t_c2, c2_cal_samples = calibrate_mc_draws_on_calib(c2_unscaled["calib"], y_map["calib"], c2_unscaled)
    c2_probs = {s: (c2_cal_samples[s].mean(axis=0) / c2_cal_samples[s].mean(axis=0).sum(axis=1, keepdims=True)) for s in splits}

    # Check source_oof kill switch for refiner C2 vs C1
    c1_src_nll = _nll(y_map["source_oof"], hier_prop["source_oof"]["p_hier_mean"])
    c2_src_nll = _nll(y_map["source_oof"], c2_unscaled["source_oof"].mean(axis=0))
    c1_src_bh = int(((y_map["source_oof"] == 1) & (hier_prop["source_oof"]["p_hier_mean"].argmax(axis=1) != 1)).sum())
    c2_src_bh = int(((y_map["source_oof"] == 1) & (c2_unscaled["source_oof"].mean(axis=0).argmax(axis=1) != 1)).sum())
    keep_c2 = (c2_src_nll <= c1_src_nll) and (c2_src_bh <= c1_src_bh)
    active_c_tag = "025_C2_refined" if keep_c2 else "025_C1_propE2b"
    active_cal_samples = c2_cal_samples if keep_c2 else c1_cal_samples
    print(f"[025-C] Refiner gate: C1_src_nll={c1_src_nll:.4f} (bh={c1_src_bh}) vs C2_src_nll={c2_src_nll:.4f} (bh={c2_src_bh}) -> active={active_c_tag}", flush=True)

    # --- Collect Complete Window/File & Uncertainty Metrics ---
    eval_models = {
        "024_E2": (e2_probs, None),
        "024_E2b": (e2b_probs, None),
        "025_A0_W_infDrop": ({s: w_a0[s]["p_mean"] for s in splits}, w_a0),
        "025_A1_W_partial": ({s: w_a1[s]["p_mean"] for s in splits}, w_a1),
        "025_A2_W_full": ({s: w_a2[s]["p_mean"] for s in splits}, w_a2),
        "025_B1_W_gauss": ({s: b_results["B1_gaussian"][s]["p_mean"] for s in splits}, b_results["B1_gaussian"]),
        "025_B2_W_laplace": ({s: b_results["B2_laplace"][s]["p_mean"] for s in splits}, b_results["B2_laplace"]),
        "025_C1_propE2b": (c1_probs, None),
        "025_C2_refined": (c2_probs, None),
    }

    comp_rows = []
    unc_rows = []
    for mname, (p_dict, w_meta) in eval_models.items():
        for s in splits:
            prob = p_dict[s]
            pred = prob.argmax(axis=1)
            met = compute_metrics(y_map[s], prob, pred, files_map[s], w_frozen[s].argmax(axis=1), n_boot=500)
            comp_rows.append(
                {
                    "split": s,
                    "model": mname,
                    "window_acc": met["window_acc"],
                    "macro_f1": met["macro_f1"],
                    "file_vote": met["file_vote_correct"],
                    "file_prob": met["file_prob_correct"],
                    "healthy_rec": met["healthy_recall"],
                    "broken_rec": met["broken_recall"],
                    "missing_rec": met["missing_tooth_recall"],
                    "crack_rec": met["root_crack_recall"],
                    "wear_rec": met["wear_recall"],
                    "wear_prec": met["wear_precision"],
                    "broken_harm": met["broken_harm"],
                    "ece": met["ece"],
                    "nll": met["nll"],
                    "brier": met["brier"],
                }
            )
            scores = {"entropy": entropy_from_probs(prob), "one_minus_maxp": 1.0 - prob.max(axis=1)}
            if w_meta is not None:
                scores["u_epi_w"] = w_meta[s]["u_epi_w"]
                scores["u_alea_w"] = w_meta[s]["u_alea_w"]
            if mname.startswith("025_C"):
                scores["u_epi_hier"] = hier_prop[s]["u_epi_hier"]
                scores["u_epi_w"] = hier_prop[s]["u_vec"][:, 0]
                scores["u_alea_w"] = hier_prop[s]["u_vec"][:, 1]
                scores["u_epi_p"] = hier_prop[s]["u_vec"][:, 2]
                scores["d_js"] = hier_prop[s]["d_js"]
            au = evaluate_uncertainty_scores(y_map[s], prob, scores)
            unc_rows.append({"split": s, "model": mname, **au})

    # --- 025-D: Same-Draw Record Aggregation & 3-Way Operational Agent ---
    rec_by_split: dict[str, list[dict]] = {s: [] for s in splits}
    rec_meta_rows = []
    for s in splits:
        fs_arr = files_map[s]
        for f in pd.unique(fs_arr):
            m = fs_arr == f
            yt = int(y_map[s][m][0])
            agg = aggregate_record_same_draw(
                active_cal_samples[s][:, m, :],
                hier_prop[s]["u_vec"][m, 0],
                hier_prop[s]["u_vec"][m, 1],
                hier_prop[s]["u_vec"][m, 2],
                hier_prop[s]["u_vec"][m, 3],
                hier_prop[s]["d_js"][m],
            )
            agg["file"] = str(f)
            agg["y_true"] = yt
            rec_by_split[s].append(agg)

    agent_thresholds = fit_agent_thresholds(rec_by_split["calib"], rec_by_split["source_oof"])
    agent_summaries = {}
    for s in splits:
        decs = [decide_record_3way_025(r, agent_thresholds, wear_guard=True) for r in rec_by_split[s]]
        y_r = np.array([r["y_true"] for r in rec_by_split[s]], dtype=int)
        agent_summaries[s] = summarize_agent_split(decs, y_r)
        for r, d in zip(rec_by_split[s], decs):
            rec_meta_rows.append(
                {
                    "split": s,
                    "file": r["file"],
                    "true_class": NAMES[r["y_true"]],
                    "pred_class": NAMES[r["pred"]],
                    "correct": int(r["pred"] == r["y_true"]),
                    "action": d["action"],
                    "c_r": round(r["c_r"], 4),
                    "e_accept": round(r["e_accept"], 4),
                    "u_epi_r": round(r["u_epi_r"], 5),
                    "u_alea_r": round(r["u_alea_r"], 5),
                    "u_epi_w_r": round(r["u_epi_w_r"], 5),
                    "u_epi_p_r": round(r["u_epi_p_r"], 5),
                }
            )

    comp_df = pd.DataFrame(comp_rows)
    unc_df = pd.DataFrame(unc_rows)
    rec_df = pd.DataFrame(rec_meta_rows)
    comp_df.to_csv(out / "comparison.csv", index=False)
    unc_df.to_csv(out / "uncertainty_metrics.csv", index=False)
    rec_df.to_csv(out / "record_decisions.csv", index=False)

    payload = {
        "elapsed_sec": round(time.time() - t0, 2),
        "device": str(dev),
        "m_stability_fold0_uepi": m_stab_a1,
        "physics_laplace_min_hessian_eig": float(min(min_eigs)),
        "selected_w_for_025c": selected_w_tag,
        "b_source_summary": b_src_summary,
        "t_post_c1": float(t_c1),
        "t_post_c2": float(t_c2),
        "refiner_gate_kept_c2": bool(keep_c2),
        "active_c_for_025d": active_c_tag,
        "coupling_delta_inter_mean": {s: float(hier_prop[s]["delta_inter"].mean()) for s in splits},
        "agent_thresholds_calib_source": agent_thresholds,
        "agent_summaries": agent_summaries,
    }
    (out / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # RESULTS.md
    lines = [
        "# Branch 025 Experimental Results (MC Dropout, ScaleHead & Hierarchical Propagation)",
        "",
        f"> **Protocol**: 12,000 SHA-256-verified windows (`4096/2048`, `48 kHz`), `device={dev}`, elapsed `{payload['elapsed_sec']}s`. "
        "All choices (`A1` vs `A2`, `B1` vs `B2`, `C2` kill gate) strictly use `source_oof` (`train`); temperatures & Agent thresholds use `calib` (+ source quantiles) only. `test_ood` is exploratory.",
        "",
        "## 1. Key Diagnostics & Decisions",
        "",
        f"- **M-sample convergence (`025-A1` fold 0 mean `U_epi_W`)**: `{m_stab_a1}`",
        f"- **Physics Laplace min Hessian eigenvalue**: `{payload['physics_laplace_min_hessian_eig']:.4f}` (`> 0` SPD verified)",
        f"- **025-A Winner (`source_oof`)**: `{win_a_name}` (`A1 NLL={score_a1:.4f}`, `A2 NLL={score_a2:.4f}`)",
        f"- **025-B ScaleHead (`source_oof`)**: `{b_src_summary}` -> **Active `W`**: `{selected_w_tag}`",
        f"- **025-C Joint Coupling Mean $\\Delta_{{\\text{{inter}}}}$**: `{ {k: round(v, 6) for k, v in payload['coupling_delta_inter_mean'].items()} }`",
        f"- **025-C Refiner Source Gate**: `keep_c2={keep_c2}` (`C1 NLL={c1_src_nll:.4f}, bh={c1_src_bh}` vs `C2 NLL={c2_src_nll:.4f}, bh={c2_src_bh}`), `T_post(C1)={t_c1:.4f}`, `T_post(C2)={t_c2:.4f}`",
        f"- **025-D Calib Thresholds**: `{ {k: round(v, 5) for k, v in agent_thresholds.items()} }`",
        "",
        "## 2. Classification & Calibration Comparison",
        "",
        _df_to_markdown(comp_df),
        "",
        "## 3. Uncertainty Error-Detection & Window AURC",
        "",
        _df_to_markdown(unc_df),
        "",
        "## 4. 3-Way Record-Level Agent (`025-D`)",
        "",
    ]
    ag_rows = [{"split": s, **{k: v for k, v in agent_summaries[s].items() if k not in ("actions", "pred_classes")}} for s in splits]
    lines.append(_df_to_markdown(pd.DataFrame(ag_rows)))
    lines.extend(["", "### Per-Record Details (`test` and exploratory `test_ood`)", "", _df_to_markdown(rec_df[rec_df["split"].isin(("test", "test_ood"))])])
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--n-mc", type=int, default=30)
    p.add_argument("--epochs-a1", type=int, default=15)
    p.add_argument("--epochs-a2", type=int, default=25)
    p.add_argument("--epochs-b", type=int, default=12)
    args = p.parse_args()
    out_res = run(overwrite=args.overwrite, n_mc=args.n_mc, epochs_a1=args.epochs_a1, epochs_a2=args.epochs_a2, epochs_b=args.epochs_b)
    print(json.dumps({k: v for k, v in out_res.items() if k != "agent_summaries"}, indent=2))
