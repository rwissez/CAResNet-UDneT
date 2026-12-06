"""Build aligned three-stage trajectories from already exported final predictions."""
from pathlib import Path
import argparse
import json
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def build_report(output):
    output = Path(output)
    table = pd.read_csv(output / "comparison.csv")
    transitions = pd.read_csv(output / "transitions.csv")
    risk_metrics = {}
    for split in ("train", "calib", "test", "test_ood"):
        original = pd.read_csv(output / "A" / f"{split}.csv")
        joint = original[["sample_id", "window_sha256", "file", "speed", "condition", "y_true", "true_class"]].set_index("sample_id")
        for stage in ("A", "B", "C"):
            frame = pd.read_csv(output / stage / f"{split}.csv").set_index("sample_id")
            if not frame.index.is_unique or set(frame.index) != set(joint.index):
                raise ValueError("sample IDs differ between stages")
            if not (joint.window_sha256 == frame.loc[joint.index, "window_sha256"]).all():
                raise ValueError("window contents differ between stages")
            columns = ["pred", "predicted_class", "confidence", "entropy", "gate_mean", "gate_std", "residual_ratio", "estimated_base_error"]
            joint = joint.join(frame[columns].add_prefix(stage + "_"))
            joint[stage + "_correct"] = joint[stage + "_pred"] == joint.y_true
        joint.to_csv(output / f"trajectories_{split}.csv")
        original_errors = (~joint.A_correct).astype(int)
        risk_metrics[split] = {"base_error_brier": float(brier_score_loss(original_errors, joint.C_estimated_base_error)),
                              "risk_std": float(joint.C_estimated_base_error.std()),
                              "gate_mean": float(joint.C_gate_mean.mean()),
                              "gate_between_window_std": float(joint.C_gate_mean.std()),
                              "correction_relative_rms": float(joint.B_residual_ratio.mean())}
        if original_errors.nunique() == 2:
            risk_metrics[split]["base_error_auroc"] = float(roc_auc_score(original_errors, joint.C_estimated_base_error))
    (output / "risk_diagnostics.json").write_text(json.dumps(risk_metrics, indent=2), encoding="utf-8")
    selection_b = json.loads((output / "B" / "selection.json").read_text())
    selection_c = json.loads((output / "C" / "selection.json").read_text())
    rows = ["# 007 三阶段正式运行记录", "", "A：冻结的原 CAResNet；B：加入特征修正；C：加入错误风险估计和局部门控。", "",
            "|阶段|数据划分|准确率|Macro-F1|缺齿召回|磨损召回|", "|---|---|---:|---:|---:|---:|"]
    for row in table.itertuples():
        if row.split in ("test", "test_ood"):
            rows.append(f"|{row.stage}|{row.split}|{row.accuracy:.4f}|{row.macro_f1:.4f}|{row.recall_missing_tooth:.4f}|{row.recall_wear:.4f}|")
    rows += ["", f"B 最佳轮次：{selection_b['best_epoch']}；C 最佳轮次：{selection_c['best_epoch']}。",
             "第 0 轮表示选择了训练前候选，不能将其描述为训练出的增益。", "",
             "|数据划分|阶段变化|错→对|对→错|净修正窗口数|", "|---|---|---:|---:|---:|"]
    for row in transitions[(transitions["class"] == "all") & transitions.split.isin(["test", "test_ood"])].to_dict("records"):
        rows.append(f"|{row['split']}|{row['from']}→{row['to']}|{row['wrong_to_right']}|{row['right_to_wrong']}|{row['wrong_to_right']-row['right_to_wrong']}|")
    if selection_c["best_epoch"] == 0:
        rows += ["", "**门控未获得验证收益：最终选择的是初始化门控，g≈0.1192，为常数。虽然风险头已训练且风险值会变化，但最终所选门控没有使用该风险调整修正强度。因此不能把 C 描述为已实现有效的不确定性自适应分类。**"]
    target_info = json.loads((output / "C" / "risk_targets.json").read_text())
    rows += ["", f"留出训练监督共 {target_info['windows']} 个窗口，原模型错误 {target_info['errors']} 个。", "",
             "|划分|原模型错误风险 AUROC|风险 Brier|平均修正相对幅度|门控跨窗口标准差|",
             "|---|---:|---:|---:|---:|"]
    for split in ("calib", "test", "test_ood"):
        m = risk_metrics[split]
        auroc = m.get("base_error_auroc", float("nan"))
        rows.append(f"|{split}|{auroc:.4f}|{m['base_error_brier']:.4f}|{m['correction_relative_rms']:.4f}|{m['gate_between_window_std']:.6f}|")
    rows += ["", "本报告使用固定阶段的真实 test/OOD 输出，未用验证结果替代。单种子、相邻窗口相关、每工况原文件少；不宣称统计显著。",
             "历史开发已检查这些测试数据，本报告不构成全新留出数据上的确认性结论。",
             "风险值估计原分类器出错概率，不是最终分类的已校准错误概率，也不构成认知/偶然不确定性分解。",
             "逐窗口 A/B/C 对照见 trajectories_test.csv 和 trajectories_test_ood.csv。"]
    (output / "REPORT.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for i, split in enumerate(("test", "test_ood")):
        for j, stage in enumerate(("A", "B", "C")):
            result = json.loads((output / stage / f"{split}_metrics.json").read_text())
            matrix = result["confusion"]
            ax = axes[i, j]
            ax.imshow(matrix, vmin=0, vmax=300, cmap="Blues")
            for r in range(5):
                for c in range(5):
                    ax.text(c, r, str(matrix[r][c]), ha="center", va="center", color="white" if matrix[r][c] > 150 else "black")
            labels = ["healthy", "broken", "missing", "crack", "wear"]
            ax.set_xticks(range(5), labels, rotation=45)
            ax.set_yticks(range(5), labels)
            ax.set_title(f"{stage} / {split}")
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")
    fig.tight_layout()
    fig.savefig(output / "confusion_comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build_report(parser.parse_args().output)
