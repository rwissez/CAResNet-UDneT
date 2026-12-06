"""训练"门控迭代精修器"：在窗口序列上对基模型 logits 做可学习修正。

用法：
    python scripts/train_refiner.py --exp synthetic_demo --models cnn1d resnet1d caresnet --seeds 0 1 2

流程（每个 模型 × 种子）：
    基模型前向 → 训练/校准/测试/跨工况 logits（缓存）
    → 按文件组成序列 → 训练集文件再分 85/15 训练/验证 → 训练 GRU 精修器
    → 校准集上拟合温度与阈值 → 测试集/跨工况评估
    → 与"不精修"和"一步门控平滑"对比
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from windgear.config import load_config, resolve_device, set_seed  # noqa: E402
from windgear.data.dataset import build_datasets, make_loader  # noqa: E402
from windgear.refiner import (  # noqa: E402
    build_sequences, features_from_logits, refine, train_refiner,
)
from windgear.train import load_model_from_checkpoint  # noqa: E402
from windgear.uncertainty.evaluator import evaluate_split, fit_calibration  # noqa: E402
from windgear.uncertainty.scores import entropy_from_probs, softmax_np  # noqa: E402
from windgear.util import setup_logging  # noqa: E402

SPLITS = ("train", "calib", "test", "test_ood")


def get_logits(model, ds, device, cache: Path, bs: int):
    if cache.exists():
        z = np.load(cache)
        return z["logits"], z["y"]
    model.eval()
    logits, labels = [], []
    with torch.no_grad():
        for x, y in make_loader(ds, bs, False, 0):
            logits.append(model(x.to(device)).float().cpu().numpy())
            labels.append(y.numpy())
    logits = np.concatenate(logits)
    labels = np.concatenate(labels)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, logits=logits, y=labels)
    return logits, labels


def window_acc(logits: np.ndarray, y: np.ndarray) -> float:
    return float((logits.argmax(axis=1) == y).mean())


def file_acc(probs_seq: np.ndarray, y_seq: np.ndarray) -> float:
    """[F, L, C] 概率按文件取均值后判类。"""
    pred = probs_seq.mean(axis=1).argmax(axis=1)
    return float((pred == y_seq[:, 0]).mean())


def smooth_probs(p_seq: np.ndarray) -> np.ndarray:
    """一步门控邻域平滑（与 service.py 一致：按记录内 5%/95% 分位归一化）。"""
    u = entropy_from_probs(p_seq)                     # [F, L]
    lo = np.percentile(u, 5, axis=1, keepdims=True)
    hi = np.percentile(u, 95, axis=1, keepdims=True)
    a = np.clip((u - lo) / np.maximum(hi - lo, 1e-9), 0, 1)
    if p_seq.shape[1] < 3:
        return p_seq
    nb = 0.5 * (np.concatenate([p_seq[:, :1], p_seq[:, :-1]], axis=1)
                + np.concatenate([p_seq[:, 1:], p_seq[:, -1:]], axis=1))
    out = (1 - a)[..., None] * p_seq + a[..., None] * nb
    return out / out.sum(-1, keepdims=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="outputs/synthetic_demo")
    ap.add_argument("--config", default="configs/synthetic.json")
    ap.add_argument("--models", nargs="+", default=["cnn1d", "resnet1d", "caresnet"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--val-ratio", type=float, default=0.15,
                    help="训练集内部按文件划分验证集的比例")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()
    setup_logging()

    cfg = load_config(ROOT / args.config)
    device = resolve_device(args.device)
    exp = ROOT / args.exp
    out = ROOT / "outputs" / "analysis"
    cache_dir = out / "logits"
    bs = int(cfg["eval"]["batch_size"])
    ds = build_datasets(cfg, run_quality=False)
    n_classes = len(cfg["data"]["class_names"])

    rows = []
    for m in args.models:
        for s in args.seeds:
            ckpt = exp / m / f"seed{s}" / "best.pt"
            if not ckpt.exists():
                print(f"[跳过] {ckpt} 不存在")
                continue
            set_seed(s)
            base, _ = load_model_from_checkpoint(ckpt, device)
            L = {sp: get_logits(base, ds[sp], device, cache_dir / f"{m}_seed{s}_{sp}.npz", bs)
                 for sp in SPLITS}

            # 按文件组织序列
            seqs = {}
            for sp in ("calib", "test", "test_ood"):
                seqs[sp] = build_sequences(L[sp][0], L[sp][1], ds[sp].meta["file"].to_numpy())
            feat = {sp: features_from_logits(seqs[sp][0]) for sp in seqs}

            tr_seq, tr_y, tr_names = build_sequences(
                L["train"][0], L["train"][1], ds["train"].meta["file"].to_numpy())
            tr_feat = features_from_logits(tr_seq)
            rng = np.random.default_rng(1000 + s)
            perm = rng.permutation(len(tr_feat))
            n_val = max(3, int(round(len(tr_feat) * args.val_ratio)))
            val_idx, tr_idx = perm[:n_val], perm[n_val:]

            res = train_refiner(
                tr_feat[tr_idx], tr_y[tr_idx], tr_feat[val_idx], tr_y[val_idx],
                n_classes=n_classes, epochs=args.epochs, seed=s,
                device=str(device), hidden=args.hidden,
            )
            print(f"[精修] {m} seed{s} best_epoch={res.best_epoch} "
                  f"val_acc={res.best_val_acc:.4f}")
            if args.debug:
                vb = float((tr_seq[val_idx].argmax(-1) == tr_y[val_idx]).mean())
                vr = float((refine(res.model, tr_feat[val_idx], res.feat_mean,
                                   res.feat_std, device=str(device))
                            .argmax(-1) == tr_y[val_idx]).mean())
                print(f"    val 窗口准确率 base={vb:.4f} -> refined={vr:.4f}")

            # 精修后的 logits（逐窗口，[F,L,C] -> [N,C]）
            refined = {sp: refine(res.model, feat[sp], res.feat_mean, res.feat_std,
                                  device=str(device)).reshape(-1, n_classes)
                       for sp in seqs}
            y_test, y_ood = ds["test"].y, ds["test_ood"].y

            # 校准 + 评估：基模型与精修器各自在自己的校准集 logits 上拟合温度
            ctx_base = fit_calibration(L["calib"][0], ds["calib"].y, cfg)
            ctx_ref = fit_calibration(refined["calib"], ds["calib"].y, cfg)
            Tb, Tr = ctx_base["temperature"], ctx_ref["temperature"]
            for sp, y in (("test", y_test), ("test_ood", y_ood)):
                base_ev = evaluate_split(L[sp][0], y, cfg, ctx_base)
                ref_ev = evaluate_split(refined[sp], y, cfg, ctx_ref)
                seq, lab = seqs[sp][1], seqs[sp][1]
                p_base = softmax_np(seqs[sp][0], Tb)            # [F, L, C]
                p_ref = softmax_np(refined[sp], Tr).reshape(p_base.shape)
                row = {
                    "model": m, "seed": s, "split": sp,
                    "acc_base": round(window_acc(L[sp][0], y), 4),
                    "acc_refined": round(window_acc(refined[sp], y), 4),
                    "ece_base": round(base_ev["V2"]["ece"], 4),
                    "ece_refined": round(ref_ev["V2"]["ece"], 4),
                    "aurc_base": round(base_ev["V2"]["aurc"], 4),
                    "aurc_refined": round(ref_ev["V2"]["aurc"], 4),
                    "file_acc_base": round(file_acc(p_base, lab), 4),
                    "file_acc_smooth": round(file_acc(smooth_probs(p_base), lab), 4),
                    "file_acc_refined": round(file_acc(p_ref, lab), 4),
                }
                rows.append(row)
                print("   ", json.dumps(row, ensure_ascii=False))
                if args.debug:
                    pb = L[sp][0].argmax(1)
                    pr = refined[sp].argmax(1)
                    chg = pb != pr
                    fixed = int(((pb != y) & (pr == y)).sum())
                    broke = int(((pb == y) & (pr != y)).sum())
                    print(f"    {sp}: 改动窗口 {chg.mean():.3f}，修正 {fixed}，改坏 {broke}")

    df = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "refiner.csv", index=False, encoding="utf-8-sig")
    agg = df.groupby(["model", "split"])[
        ["acc_base", "acc_refined", "ece_base", "ece_refined",
         "aurc_base", "aurc_refined", "file_acc_base", "file_acc_smooth", "file_acc_refined"]
    ].mean().round(4).reset_index()
    agg.to_csv(out / "refiner_summary.csv", index=False, encoding="utf-8-sig")

    lines = ["# 门控迭代精修器结果（3 种子均值）", "",
             "| 模型 | 划分 | 窗口准确率 base→精修 | ECE base→精修 | AURC base→精修 | 文件准确率 base→平滑→精修 |",
             "|---|---|---|---|---|---|"]
    for _, r in agg.iterrows():
        lines.append(
            f"| {r.model} | {r.split} | {r.acc_base:.4f}→{r.acc_refined:.4f} | "
            f"{r.ece_base:.4f}→{r.ece_refined:.4f} | {r.aurc_base:.4f}→{r.aurc_refined:.4f} | "
            f"{r.file_acc_base:.4f}→{r.file_acc_smooth:.4f}→{r.file_acc_refined:.4f} |")
    (out / "refiner_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
