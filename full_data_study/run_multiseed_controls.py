"""Multi-seed (5 seeds) scientific controls on the canonical 300-window x 40-file protocol.

1. Branch 025 2x2 causal ablation across seeds 0..4:
   - M1_det_A1: partial fine-tuned A1 evaluated deterministically + MAP P/WB
   - M2_mc_W_only: A1 with MC Dropout (M=30) + MAP P/WB
   - M3_phys_laplace_only: deterministic A1 + Physics Laplace (M=30, S=16)
   - M4_C1_joint: joint MC Dropout (M=30) + Physics Laplace (M=30, S=16)
   Plus frozen 024_E2b baseline reference.

2. Branch 027 5-seed stability of GAP+GMP specialized Group-2 head + D2 soft fusion.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
THIS_DIR = Path(__file__).resolve().parent
for p in (str(ROOT), str(THIS_DIR), str(ROOT / "024"), str(ROOT / "025"), str(ROOT / "027")):
    if p not in sys.path:
        sys.path.insert(0, p)

from data_025 import load_or_build_window_cache  # noqa: E402
from hierarchical_propagation import propagate_joint_hierarchical  # noqa: E402
from mc_caresnet import MCCAResNet, mc_predict, train_mc_caresnet  # noqa: E402
from metrics_suite import classification_metrics, record_decision_metrics, trustworthiness_metrics  # noqa: E402
from physics_laplace import PhysicsLaplaceModel  # noqa: E402
from routing_factorized import apply_temperature, factorized_posterior, fit_post_temperature  # noqa: E402
from windgear.uncertainty.epistemic import disable_mc_dropout  # noqa: E402


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@torch.no_grad()
def _det_predict(model: MCCAResNet, x: np.ndarray, batch_size: int = 256, device=None) -> np.ndarray:
    dev = torch.device(device) if device is not None else next(model.parameters()).device
    model.eval()
    disable_mc_dropout(model)
    xt = torch.from_numpy(np.asarray(x, dtype=np.float32))
    out = []
    for i0 in range(0, len(xt), batch_size):
        probs = F.softmax(model(xt[i0 : i0 + batch_size].to(dev)).float(), dim=-1).cpu().numpy().astype(np.float64)
        probs = np.clip(probs, 1e-12, 1.0)
        probs /= probs.sum(axis=1, keepdims=True)
        out.append(probs)
    return np.concatenate(out, axis=0)


def _calibrate_draws(unscaled_by_split: dict[str, np.ndarray], y_calib: np.ndarray) -> tuple[float, dict[str, np.ndarray]]:
    """Apply scalar T_post fitted on mean calib posterior to each draw (matching 025)."""
    cal_arr = unscaled_by_split["calib"]
    p_cal_mean = cal_arr if cal_arr.ndim == 2 else cal_arr.mean(axis=0)
    p_cal_mean = np.clip(p_cal_mean, 1e-12, 1.0)
    p_cal_mean /= p_cal_mean.sum(axis=1, keepdims=True)
    temp = fit_post_temperature(p_cal_mean, y_calib)
    cal_means = {}
    for sp, arr in unscaled_by_split.items():
        if arr.ndim == 2:
            cal_means[sp] = apply_temperature(arr, temp)
        else:
            m_cnt = arr.shape[0]
            draws = np.stack([apply_temperature(arr[m], temp) for m in range(m_cnt)], axis=0)
            pm = np.clip(draws.mean(axis=0), 1e-12, 1.0)
            pm /= pm.sum(axis=1, keepdims=True)
            cal_means[sp] = pm
    return float(temp), cal_means


def _df_to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    return "\n".join([
        "| " + " | ".join(str(c) for c in cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
        *["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False, name=None)],
    ])


def run_025_multiseed(seeds=(0, 1, 2, 3, 4), n_mc=30, n_alea=16, epochs=15, lr=5e-5):
    t0 = time.time()
    out_dir = THIS_DIR / "outputs" / "multiseed_025"
    out_dir.mkdir(parents=True, exist_ok=True)
    pipeline = ROOT / "015/b/outputs_40/pipeline"
    features = ROOT / "024/outputs/features_300"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    win_cache = load_or_build_window_cache(pipeline=pipeline, features=features)
    t21 = _load_mod("t021_ms", ROOT / "021/train.py")
    splits = ("source_oof", "calib", "test", "test_ood")

    phys = {s: pd.read_csv(features / f"{s}.csv") for s in ("train", "calib", "test", "test_ood")}
    wave = {s: pd.read_csv(pipeline / "A" / f"{s}.csv") for s in ("calib", "test", "test_ood")}
    oof = t21.load_oof(pipeline / "oof")
    frames = {"source_oof": t21.joined(oof, phys["train"])}
    for s in ("calib", "test", "test_ood"):
        frames[s] = t21.joined(wave[s], phys[s])
    for s in splits:
        frames[s]["window_sha256"] = frames[s]["window_sha256_w"]

    y_map = {s: frames[s]["y_true"].to_numpy(dtype=int) for s in splits}
    files_map = {s: frames[s]["file"].to_numpy() for s in splits}
    src = frames["source_oof"]
    spd_src = src["speed"].to_numpy(dtype=float)
    uniq_speeds = sorted(np.unique(spd_src).tolist())
    x_src, y_src = win_cache["source_oof"]["x"], win_cache["source_oof"]["y"]

    # Deterministic MAP Physics fits once (MAP point estimate is deterministic across seeds)
    pl_folds = {}
    for k, spd in enumerate(uniq_speeds):
        held = spd_src == spd
        pl_folds[k] = PhysicsLaplaceModel(c_reg=0.1).fit(src.loc[~held])
    pl_full = PhysicsLaplaceModel(c_reg=0.1).fit(src)

    records = []
    for seed in seeds:
        print(f"[025-multiseed] Running seed={seed}...", flush=True)
        seed_dir = out_dir / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)

        # Sample physics Laplace per seed
        phys_lap = {
            "source_oof": {
                "p_samples": np.zeros((n_mc, len(src), 5), dtype=np.float64),
                "q_wb_samples": np.zeros((n_mc, len(src)), dtype=np.float64),
                "p_map": np.zeros((len(src), 5), dtype=np.float64),
                "q_wb_map": np.zeros(len(src), dtype=np.float64),
            }
        }
        for k, spd in enumerate(uniq_speeds):
            held = spd_src == spd
            sm = pl_folds[k].sample_posteriors(src.loc[held], m_samples=n_mc, s_jitter=n_alea, seed=seed + k)
            phys_lap["source_oof"]["p_samples"][:, held, :] = sm["p_samples"]
            phys_lap["source_oof"]["q_wb_samples"][:, held] = sm["q_wb_samples"]
            phys_lap["source_oof"]["p_map"][held] = sm["p_map"]
            phys_lap["source_oof"]["q_wb_map"][held] = sm["q_wb_map"]
        for s in ("calib", "test", "test_ood"):
            phys_lap[s] = pl_full.sample_posteriors(frames[s], m_samples=n_mc, s_jitter=n_alea, seed=seed + 50)

        # Train or load A1 (4 OOF + full)
        w_det = {"source_oof": np.zeros((len(src), 5), dtype=np.float64)}
        w_mc = {"source_oof": np.zeros((n_mc, len(src), 5), dtype=np.float64)}
        for k, spd in enumerate(uniq_speeds):
            held = spd_src == spd
            ckpt_p = seed_dir / f"A1_fold{k}.pt"
            if seed == 0 and (ROOT / f"025/outputs/checkpoints/A1_partial_fold{k}.pt").exists():
                m_k = MCCAResNet(0.10, 0.15, 0.20).to(dev)
                m_k.load_state_dict(torch.load(ROOT / f"025/outputs/checkpoints/A1_partial_fold{k}.pt", map_location=dev, weights_only=True))
            elif ckpt_p.exists():
                m_k = MCCAResNet(0.10, 0.15, 0.20).to(dev)
                m_k.load_state_dict(torch.load(ckpt_p, map_location=dev, weights_only=True))
            else:
                m_k = train_mc_caresnet(
                    x_src[~held], y_src[~held],
                    init_ckpt=pipeline / "oof" / f"fold_{k}" / "stage_a_best.pt",
                    mode="partial", epochs=epochs, lr=lr, seed=seed * 10 + k, device=dev,
                )
                torch.save(m_k.state_dict(), ckpt_p)
            w_det["source_oof"][held] = _det_predict(m_k, x_src[held], device=dev)
            w_mc["source_oof"][:, held, :] = mc_predict(m_k, x_src[held], n_samples=n_mc, seed=seed + k, device=dev)["p_samples"]

        full_ckpt = seed_dir / "A1_full.pt"
        if seed == 0 and (ROOT / "025/outputs/checkpoints/A1_partial_full.pt").exists():
            m_full = MCCAResNet(0.10, 0.15, 0.20).to(dev)
            m_full.load_state_dict(torch.load(ROOT / "025/outputs/checkpoints/A1_partial_full.pt", map_location=dev, weights_only=True))
        elif full_ckpt.exists():
            m_full = MCCAResNet(0.10, 0.15, 0.20).to(dev)
            m_full.load_state_dict(torch.load(full_ckpt, map_location=dev, weights_only=True))
        else:
            m_full = train_mc_caresnet(
                x_src, y_src, init_ckpt=pipeline / "stage_a.pt",
                mode="partial", epochs=epochs, lr=lr, seed=seed * 10 + 100, device=dev,
            )
            torch.save(m_full.state_dict(), full_ckpt)
        for s in ("calib", "test", "test_ood"):
            w_det[s] = _det_predict(m_full, win_cache[s]["x"], device=dev)
            w_mc[s] = mc_predict(m_full, win_cache[s]["x"], n_samples=n_mc, seed=seed + 200, device=dev)["p_samples"]

        # Construct the 4 causal ablation variants
        variants = {}
        # M1: Deterministic A1 + MAP P/WB
        variants["M1_det_A1"] = {
            s: factorized_posterior(w_det[s], phys_lap[s]["p_map"], q_wear=phys_lap[s]["q_wb_map"])
            for s in splits
        }
        # M2: MC Dropout W (M=30) + MAP P/WB
        variants["M2_mc_W_only"] = {
            s: propagate_joint_hierarchical(
                w_mc[s],
                np.broadcast_to(phys_lap[s]["p_map"][None, :, :], (n_mc, len(y_map[s]), 5)),
                np.broadcast_to(phys_lap[s]["q_wb_map"][None, :], (n_mc, len(y_map[s]))),
            )
            for s in splits
        }
        # M3: Deterministic A1 + Physics Laplace (M=30)
        variants["M3_phys_laplace_only"] = {
            s: propagate_joint_hierarchical(
                np.broadcast_to(w_det[s][None, :, :], (n_mc, len(y_map[s]), 5)),
                phys_lap[s]["p_samples"],
                phys_lap[s]["q_wb_samples"],
            )
            for s in splits
        }
        # M4: Full Joint MC W + Physics Laplace (C1)
        variants["M4_C1_joint"] = {
            s: propagate_joint_hierarchical(w_mc[s], phys_lap[s]["p_samples"], phys_lap[s]["q_wb_samples"])
            for s in splits
        }

        for vname, raw_v in variants.items():
            if isinstance(raw_v["calib"], dict):
                draws_map = {s: raw_v[s]["p_hier_samples"] for s in splits}
                u_epi_map = {s: raw_v[s]["u_epi_hier"] for s in splits}
            else:
                draws_map = raw_v
                u_epi_map = {s: None for s in splits}
            temp, cal_probs = _calibrate_draws(draws_map, y_map["calib"])
            rec_dec = record_decision_metrics(frames, cal_probs)
            for s in splits:
                cls_m = classification_metrics(y_map[s], cal_probs[s], files_map[s])
                tru_m = trustworthiness_metrics(y_map[s], cal_probs[s], u_epi=u_epi_map[s])
                records.append({
                    "seed": int(seed),
                    "variant": vname,
                    "split": s,
                    "temperature": round(temp, 4),
                    **{k: cls_m[k] for k in ("window_acc", "macro_f1", "file_vote_acc", "file_prob_acc", "broken_harm", "healthy_recall", "wear_recall", "wear_precision")},
                    **{k: tru_m[k] for k in ("ece", "nll", "brier", "err_auroc_msp", "err_auprc_msp", "aurc_msp", "err_auroc_ent", "aurc_ent", "msp_risk@80")},
                    "err_auroc_epi": tru_m.get("err_auroc_epi"),
                    "aurc_epi": tru_m.get("aurc_epi"),
                    "rec_acc_B": rec_dec[s]["record_acc_schemeB"],
                    "rec_cov": rec_dec[s]["coverage"],
                    "rec_sel_risk": rec_dec[s]["selective_risk"],
                    "rec_cost": rec_dec[s]["policy_cost"],
                })

    df = pd.DataFrame(records)
    df.to_csv(out_dir / "per_seed.csv", index=False)

    num_cols = [c for c in df.columns if c not in ("seed", "variant", "split")]
    agg_rows = []
    for (variant, split), g in df.groupby(["variant", "split"], sort=False):
        row = {"variant": variant, "split": split, "n_seeds": int(len(g))}
        for c in num_cols:
            vals = pd.to_numeric(g[c], errors="coerce").dropna()
            if len(vals):
                row[f"{c}_mean"] = round(float(vals.mean()), 4)
                row[f"{c}_std"] = round(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, 4)
        agg_rows.append(row)
    agg_df = pd.DataFrame(agg_rows)
    agg_df.to_csv(out_dir / "summary.csv", index=False)

    compact_rows = []
    for r in agg_rows:
        compact_rows.append({
            "split": r["split"],
            "variant": r["variant"],
            "acc": f"{r['window_acc_mean']:.4f}±{r['window_acc_std']:.4f}",
            "macro_f1": f"{r['macro_f1_mean']:.4f}±{r['macro_f1_std']:.4f}",
            "broken_harm": f"{r['broken_harm_mean']:.1f}±{r['broken_harm_std']:.1f}",
            "ece": f"{r['ece_mean']:.4f}±{r['ece_std']:.4f}",
            "nll": f"{r['nll_mean']:.4f}±{r['nll_std']:.4f}",
            "err_auroc_msp": f"{r['err_auroc_msp_mean']:.4f}±{r['err_auroc_msp_std']:.4f}",
            "aurc_msp": f"{r['aurc_msp_mean']:.4f}±{r['aurc_msp_std']:.4f}",
            "rec_cost": f"{r['rec_cost_mean']:.4f}±{r['rec_cost_std']:.4f}",
        })
    md = [
        f"# Branch 025 Five-Seed Causal Ablation (`seeds={list(seeds)}`, runtime={time.time()-t0:.1f}s)",
        "",
        "> Isolates `A1` partial fine-tuning (`M1_det_A1`) vs MC Dropout averaging (`M2_mc_W_only`) vs Physics Laplace (`M3_phys_laplace_only`) vs Joint Hierarchical Propagation (`M4_C1_joint`). Same trained `A1` checkpoints evaluated across all 4 variants per seed.",
        "",
        _df_to_md(pd.DataFrame(compact_rows)),
    ]
    (out_dir / "RESULTS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out_dir / "results.json").write_text(json.dumps({"per_seed": records, "summary": agg_rows}, indent=2), encoding="utf-8")
    print(f"[025-multiseed] Done in {time.time()-t0:.1f}s -> {out_dir}", flush=True)


def run_027_multiseed(seeds=(0, 1, 2, 3, 4), epochs=40):
    t0 = time.time()
    out_dir = THIS_DIR / "outputs" / "multiseed_027"
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    tw027 = _load_mod("tw027_ms", ROOT / "027/train_waveform.py")
    r027 = _load_mod("r027_ms", ROOT / "027/run_027.py")
    fus027 = _load_mod("fus027_ms", ROOT / "027/hierarchical_fusion.py")

    frames = r027.read_features(ROOT / "024/outputs/features_300")
    split_frames = {"source_oof": frames["train"], **{s: frames[s] for s in ("calib", "test", "test_ood")}}
    y_map = {sp: split_frames[sp]["y_true"].to_numpy(dtype=int) for sp in split_frames}
    files_map = {sp: split_frames[sp]["file"].to_numpy() for sp in split_frames}

    # Load frozen 015 feature caches & 027 D2 physics npz
    train_x, train_y, train_meta = tw027.load_cache(ROOT / "015/b/outputs_40/pipeline/feature_cache/train.pt")
    speeds = sorted(train_meta.speed.unique())
    fold_features = {}
    for k in range(4):
        item = torch.load(ROOT / f"027/outputs/formal_20261210/A/fold_cache/fold_{k}.pt", map_location="cpu", weights_only=False)
        fold_features[k] = item["features"]
    target_caches = {s: tw027.load_cache(ROOT / f"015/b/outputs_40/pipeline/feature_cache/{s}.pt") for s in ("calib", "test", "test_ood")}

    phys = {}
    for sp in ("source_oof", "calib", "test", "test_ood"):
        pz = np.load(ROOT / f"027/outputs/formal_20261210/physics_{sp}.npz")
        phys[sp] = (pz["g1"], pz["q_two_stage"])

    records = []
    for seed in seeds:
        print(f"[027-multiseed] Running seed={seed}...", flush=True)
        oof_prob = np.full((len(train_y), 2), np.nan)
        for k, spd in enumerate(speeds):
            held = (train_meta.speed.to_numpy() == spd)
            xf = fold_features[k]
            m_k = tw027.fit_head(xf[~held], train_y[~held], "gap_gmp", epochs, dev, seed=seed * 100 + k)
            oof_prob[held] = tw027.score(m_k, xf[held], dev)

        m_full = tw027.fit_head(train_x, train_y, "gap_gmp", epochs, dev, seed=seed * 100)
        w2_raw = {
            "source_oof": pd.DataFrame({"sample_id": train_meta.sample_id, "file": train_meta.file, "y_true": train_y.numpy(), "p_healthy": oof_prob[:, 0], "p_root_crack": oof_prob[:, 1]})
        }
        for sp in ("calib", "test", "test_ood"):
            tx, ty, tmeta = target_caches[sp]
            tp = tw027.score(m_full, tx, dev)
            w2_raw[sp] = pd.DataFrame({"sample_id": tmeta.sample_id, "file": tmeta.file, "y_true": ty.numpy(), "p_healthy": tp[:, 0], "p_root_crack": tp[:, 1]})

        # Align strictly to physics row order
        raw_fused = {}
        for sp in ("source_oof", "calib", "test", "test_ood"):
            fr = split_frames[sp]
            al = fr[["sample_id", "file", "y_true"]].merge(w2_raw[sp], on="sample_id", how="left", validate="one_to_one", suffixes=("_p", "_w"))
            assert (al.y_true_p == al.y_true_w).all() and (al.file_p == al.file_w).all()
            w2 = np.clip(al[["p_healthy", "p_root_crack"]].to_numpy(dtype=float), 1e-12, 1.0)
            w2 /= w2.sum(axis=1, keepdims=True)
            g, q2 = phys[sp]
            raw_fused[sp] = fus027.fuse_soft(g, q2, w2)

        temp = fit_post_temperature(raw_fused["calib"], y_map["calib"])
        cal_probs = {sp: apply_temperature(raw_fused[sp], temp) for sp in split_frames}
        rec_dec = record_decision_metrics(split_frames, cal_probs)

        for sp in split_frames:
            cls_m = classification_metrics(y_map[sp], cal_probs[sp], files_map[sp])
            tru_m = trustworthiness_metrics(y_map[sp], cal_probs[sp])
            records.append({
                "seed": int(seed),
                "split": sp,
                "temperature": round(temp, 4),
                **{k: cls_m[k] for k in ("window_acc", "macro_f1", "file_vote_acc", "file_prob_acc", "broken_harm", "healthy_recall", "root_crack_recall", "wear_recall", "wear_precision")},
                **{k: tru_m[k] for k in ("ece", "nll", "brier", "err_auroc_msp", "err_auprc_msp", "aurc_msp", "msp_risk@80")},
                "rec_acc_B": rec_dec[sp]["record_acc_schemeB"],
                "rec_cov": rec_dec[sp]["coverage"],
                "rec_sel_risk": rec_dec[sp]["selective_risk"],
                "rec_cost": rec_dec[sp]["policy_cost"],
            })

    df = pd.DataFrame(records)
    df.to_csv(out_dir / "per_seed.csv", index=False)
    num_cols = [c for c in df.columns if c not in ("seed", "split")]
    agg_rows = []
    for sp, g in df.groupby("split", sort=False):
        row = {"split": sp, "n_seeds": int(len(g))}
        for c in num_cols:
            vals = pd.to_numeric(g[c], errors="coerce").dropna()
            if len(vals):
                row[f"{c}_mean"] = round(float(vals.mean()), 4)
                row[f"{c}_std"] = round(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, 4)
        agg_rows.append(row)
    pd.DataFrame(agg_rows).to_csv(out_dir / "summary.csv", index=False)

    compact_rows = [{
        "split": r["split"],
        "acc": f"{r['window_acc_mean']:.4f}±{r['window_acc_std']:.4f}",
        "macro_f1": f"{r['macro_f1_mean']:.4f}±{r['macro_f1_std']:.4f}",
        "healthy_rec": f"{r['healthy_recall_mean']:.4f}±{r['healthy_recall_std']:.4f}",
        "wear_rec": f"{r['wear_recall_mean']:.4f}±{r['wear_recall_std']:.4f}",
        "broken_harm": f"{r['broken_harm_mean']:.1f}±{r['broken_harm_std']:.1f}",
        "ece": f"{r['ece_mean']:.4f}±{r['ece_std']:.4f}",
        "nll": f"{r['nll_mean']:.4f}±{r['nll_std']:.4f}",
        "err_auroc_msp": f"{r['err_auroc_msp_mean']:.4f}±{r['err_auroc_msp_std']:.4f}",
        "rec_cost": f"{r['rec_cost_mean']:.4f}±{r['rec_cost_std']:.4f}",
    } for r in agg_rows]
    md = [
        f"# Branch 027 Five-Seed Stability (`GAPGMPHead + D2_soft`, `seeds={list(seeds)}`, runtime={time.time()-t0:.1f}s)",
        "",
        _df_to_md(pd.DataFrame(compact_rows)),
    ]
    (out_dir / "RESULTS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out_dir / "results.json").write_text(json.dumps({"per_seed": records, "summary": agg_rows}, indent=2), encoding="utf-8")
    print(f"[027-multiseed] Done in {time.time()-t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    run_025_multiseed()
    run_027_multiseed()
