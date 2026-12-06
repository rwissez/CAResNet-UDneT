"""论文启发式改进的实验脚本（不重新训练，只做后处理与集成）。

python scripts/analyze_paper_ideas.py --exp synthetic_demo --mc-samples 20

做三件事：
1. 校准对比：identity / NLL 温度 / ECE 温度 / BCTS(NLL) / BCTS(ECE)
2. 认知不确定性：MC Dropout 与 3-seed 深度集成，比较 total/aleatoric/epistemic
   对"错误样本"和"跨工况样本"的区分能力
3. 把结果写成 csv 与 markdown 表格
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

from windgear.config import load_config, resolve_device  # noqa: E402
from windgear.data.dataset import build_datasets, make_loader  # noqa: E402
from windgear.train import load_model_from_checkpoint  # noqa: E402
from windgear.uncertainty.calibration import compare_calibrators  # noqa: E402
from windgear.uncertainty.epistemic import (  # noqa: E402
    decompose, ensemble_probs, mc_dropout_probs, summarize,
)
from windgear.util import setup_logging  # noqa: E402

SPLITS = ("calib", "test", "test_ood")


def get_logits(model, ds, device, cache: Path, bs: int, nw: int):
    if cache.exists():
        z = np.load(cache)
        return z["logits"], z["y"]
    model.eval()
    logits, labels = [], []
    with torch.no_grad():
        for x, y in make_loader(ds, bs, False, nw):
            logits.append(model(x.to(device)).float().cpu().numpy())
            labels.append(y.numpy())
    logits = np.concatenate(logits)
    labels = np.concatenate(labels)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, logits=logits, y=labels)
    return logits, labels


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="outputs/synthetic_demo")
    ap.add_argument("--config", default="configs/synthetic.json")
    ap.add_argument("--mc-samples", type=int, default=20)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    setup_logging()

    cfg = load_config(ROOT / args.config)
    device = resolve_device(args.device)
    exp = ROOT / args.exp
    out = ROOT / "outputs" / "analysis"
    out.mkdir(parents=True, exist_ok=True)

    ds = build_datasets(cfg, run_quality=False)
    bs, nw = int(cfg["eval"]["batch_size"]), 0
    seeds = sorted(int(p.name[4:]) for p in (exp / "caresnet").glob("seed*"))
    models = sorted(p.name for p in exp.iterdir() if p.is_dir() and p.name != "seed")

    # ---------------- 1) 校准对比 ----------------
    cal_rows = []
    cals_by_model: dict[str, dict[int, dict]] = {m: {} for m in models}
    for m in models:
        for s in seeds:
            ckpt = exp / m / f"seed{s}" / "best.pt"
            if not ckpt.exists():
                continue
            model, _ = load_model_from_checkpoint(ckpt, device)
            L = {}
            for sp in ("calib", "test", "test_ood"):
                L[sp] = get_logits(model, ds[sp], device,
                                   out / "logits" / f"{m}_seed{s}_{sp}.npz", bs, nw)
            table, cals = compare_calibrators(
                L["calib"][0], L["calib"][1], L["test"][0], L["test"][1],
                ood_logits=L["test_ood"][0], ood_y=L["test_ood"][1])
            cals_by_model[m][s] = cals
            for method, per_split in table.items():
                for split, met in per_split.items():
                    row = {"model": m, "seed": s, "method": method,
                           "split": "test_ood" if split == "ood" else split}
                    row.update({k: round(v, 5) for k, v in met.items()})
                    if method != "identity":
                        row["temperature"] = round(cals[method].temperature, 4)
                    cal_rows.append(row)
            print(f"[校准] {m} seed{s} 完成")

    cal_df = pd.DataFrame(cal_rows)
    cal_df.to_csv(out / "calibration.csv", index=False, encoding="utf-8-sig")
    agg = (cal_df.groupby(["model", "method", "split"])[["ece", "nll", "brier", "accuracy"]]
           .agg(["mean", "std"]).round(5))
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg.reset_index().to_csv(out / "calibration_summary.csv", index=False,
                             encoding="utf-8-sig")

    # ---------------- 2) 认知不确定性 ----------------
    epi_rows = []
    ens_metrics = []
    for m in models:
        test_probs, ood_probs = [], []
        for s in seeds:
            ckpt = exp / m / f"seed{s}" / "best.pt"
            if not ckpt.exists():
                continue
            model, _ = load_model_from_checkpoint(ckpt, device)
            from windgear.config import set_seed
            set_seed(s)          # MC Dropout 有随机性，固定种子保证可复现
            T = cals_by_model[m][s]["temperature_NLL"].temperature
            # MC dropout：test 与 ood 各跑一次多前向
            for sp, store in (("test", test_probs), ("test_ood", ood_probs)):
                xs = torch.as_tensor(ds[sp].x, dtype=torch.float32)
                ps = []
                for i in range(0, len(xs), bs):
                    ps.append(mc_dropout_probs(model, xs[i:i + bs].to(device),
                                               temperature=T,
                                               n_samples=args.mc_samples))
                p_samples = np.concatenate(ps, axis=1)   # [T, N, C]
                dec = decompose(p_samples)
                store.append(dec["probs"])
                y = ds[sp].y
                met = summarize(dec, y)
                met.update({"model": m, "seed": s, "estimator": "mc_dropout", "split": sp})
                epi_rows.append(met)
        if len(test_probs) >= 2:
            ens_t = decompose(ensemble_probs(test_probs))
            ens_o = decompose(ensemble_probs(ood_probs))
            y_t, y_o = ds["test"].y, ds["test_ood"].y
            met_t = summarize(ens_t, y_t)
            met_o = summarize(ens_o, y_o)
            # 合并 in-domain + OOD 一起算 OOD 检测能力
            merged = {
                "probs": np.concatenate([ens_t["probs"], ens_o["probs"]]),
                "total": np.concatenate([ens_t["total"], ens_o["total"]]),
                "aleatoric": np.concatenate([ens_t["aleatoric"], ens_o["aleatoric"]]),
                "epistemic": np.concatenate([ens_t["epistemic"], ens_o["epistemic"]]),
                "pred": np.concatenate([ens_t["pred"], ens_o["pred"]]),
            }
            y_all = np.concatenate([y_t, y_o])
            ood_mask = np.concatenate([np.zeros(len(y_t)), np.ones(len(y_o))])
            met = summarize(merged, y_all, ood_mask=ood_mask)
            ens_metrics.append({"model": m, **{
                k: round(float(v), 4) for k, v in met.items()
                if isinstance(v, (int, float, np.floating))
            }})
            met.update({"model": m, "seed": -1, "estimator": "ensemble3", "split": "test+ood"})
            epi_rows.append(met)
            print(f"[集成] {m}: {met}")

    epi_df = pd.DataFrame(epi_rows)
    epi_df.to_csv(out / "epistemic.csv", index=False, encoding="utf-8-sig")

    # ---------------- 3) markdown 摘要 ----------------
    lines = ["# 论文启示实验：校准与认知不确定性", ""]
    for split, title in (("test", "域内测试集"), ("test_ood", "跨工况集")):
        sub = cal_df[cal_df.split == split]
        lines += [f"## 1) {title}校准对比（3 种子均值）", "",
                  "| 模型 | 方法 | ECE | NLL | Brier | 准确率 |", "|---|---|---|---|---|---|"]
        for (m, meth), g in sub.groupby(["model", "method"]):
            lines.append(f"| {m} | {meth} | {g.ece.mean():.4f} | {g.nll.mean():.4f} | "
                         f"{g.brier.mean():.4f} | {g.accuracy.mean():.4f} |")
        lines.append("")
    lines += ["", "## 2) 认知 vs 偶然不确定性（MC Dropout，测试集）", "",
              "| 模型 | 种子 | AUROC(total) | AUROC(alea) | AUROC(epi) |", "|---|---|---|---|---|"]
    mc = epi_df[(epi_df.estimator == "mc_dropout") & (epi_df.split == "test")]
    for _, r in mc.iterrows():
        lines.append(f"| {r.model} | {r.seed} | {r.auroc_total:.4f} | "
                     f"{r.auroc_aleatoric:.4f} | {r.auroc_epistemic:.4f} |")
    lines += ["", "## 3) 3-seed 集成：不确定性对 OOD 的检测能力", "",
              "| 模型 | OOD-AUROC(total) | OOD-AUROC(alea) | OOD-AUROC(epi) | 域内准确率 |",
              "|---|---|---|---|---|"]
    for e in ens_metrics:
        lines.append(f"| {e['model']} | {e.get('ood_auroc_total', float('nan')):.4f} | "
                     f"{e.get('ood_auroc_aleatoric', float('nan')):.4f} | "
                     f"{e.get('ood_auroc_epistemic', float('nan')):.4f} | "
                     f"{e['accuracy']:.4f} |")
    (out / "paper_ideas_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
