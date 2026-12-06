"""Build a compact comparison of legacy CAResNet and UDNet likelihoods."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


def _read(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _get(payload: dict[str, Any], *keys: str) -> Any:
    value: Any = payload
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def _row(variant: str, path: Path) -> dict[str, Any]:
    data = _read(path)
    row: dict[str, Any] = {
        "variant": variant,
        "model": data.get("model"),
        "seed": data.get("seed"),
        "n_params": data.get("n_params"),
        "best_epoch": _get(data, "train", "best_epoch"),
        "epochs_run": _get(data, "train", "epochs_run"),
    }
    for split in ("test", "ood"):
        for metric in ("accuracy", "macro_f1", "ece", "nll", "aurc"):
            row[f"{split}_{metric}"] = _get(data, split, "V2", metric)
        row[f"{split}_coverage"] = _get(data, split, "selective", "coverage")
        row[f"{split}_selective_risk"] = _get(
            data, split, "selective", "selective_risk"
        )
    return row


def _fmt(value: Any) -> str:
    return "-" if value is None else (f"{value:.4f}" if isinstance(value, float) else str(value))


def build_baseline(
    legacy_metrics: str | Path,
    gaussian_metrics: str | Path,
    laplace_metrics: str | Path,
    out_dir: str | Path,
) -> tuple[Path, Path]:
    """Write machine-readable CSV and a human-readable Markdown summary."""
    paths = [Path(legacy_metrics), Path(gaussian_metrics), Path(laplace_metrics)]
    rows = [
        _row("legacy_caresnet", paths[0]),
        _row("gaussian", paths[1]),
        _row("laplace", paths[2]),
    ]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "likelihood_baseline.csv"
    md_path = out / "likelihood_baseline.md"
    pd.DataFrame(rows).to_csv(csv_path, index=False, encoding="utf-8-sig")

    headers = ["variant", "test_accuracy", "test_macro_f1", "ood_accuracy", "ood_macro_f1", "test_ece", "test_nll"]
    table = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        table.append("| " + " | ".join(_fmt(row.get(key)) for key in headers) + " |")
    gaussian, laplace = rows[1], rows[2]
    delta_test = laplace.get("test_accuracy") - gaussian.get("test_accuracy")
    delta_ood = laplace.get("ood_accuracy") - gaussian.get("ood_accuracy")
    markdown = "\n".join([
        "# 风电齿轮箱似然模型基线对比",
        "",
        *table,
        "",
        f"- Laplace 相对 Gaussian：测试准确率变化 {delta_test:+.4f}，跨工况准确率变化 {delta_ood:+.4f}。",
        "- `legacy_caresnet` is not a fully controlled baseline：旧实验内部划分后实际只使用 5 个训练文件，而两个 UDNet 实验使用当前预划分的 10 个训练文件；因此它只作为历史参照，不能直接归因于架构优劣。",
        "- Gaussian 与 Laplace 两行使用相同数据、seed、训练预算和门控架构，仅观测似然定义不同，可作受控比较。",
        "",
        "原始指标文件：",
        *[f"- `{path}`" for path in paths],
    ])
    md_path.write_text(markdown + "\n", encoding="utf-8")
    return csv_path, md_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--legacy", default="outputs/wt_5class_ud/caresnet/seed0/metrics.json")
    parser.add_argument("--gaussian", default="outputs/wt_5class_udnet_final/udnet_caresnet/seed0/metrics.json")
    parser.add_argument("--laplace", default="outputs/wt_5class_udnet_laplace/udnet_caresnet/seed0/metrics.json")
    parser.add_argument("--out", default="outputs/wt_5class_likelihood_baseline")
    args = parser.parse_args()
    csv_path, md_path = build_baseline(args.legacy, args.gaussian, args.laplace, args.out)
    print(csv_path)
    print(md_path)


if __name__ == "__main__":
    main()
