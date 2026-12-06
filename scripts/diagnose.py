"""单文件诊断（统一推理接口的命令行版）。

python scripts/diagnose.py --ckpt outputs/synth_demo/caresnet/seed0/best.pt \
    --run outputs/synth_demo/caresnet/seed0 --file data/synthetic/test/wear/xxx.npy
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from windgear.service import DiagnosisService  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--file", required=True)
    ap.add_argument("--run", default=None,
                    help="包含 metrics.json 的实验目录，用于读取温度与阈值")
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--method", default=None)
    ap.add_argument("--aggregation", default="mean", choices=["mean", "gate"],
                    help="记录级聚合：mean 等权 / gate 按不确定性加权")
    ap.add_argument("--no-smooth", dest="smooth", action="store_false",
                    help="关闭聚合前的门控邻域平滑（默认开启）")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--json", default=None, help="把结果写入 JSON 文件")
    args = ap.parse_args()

    T, tau = args.temperature, args.threshold
    if args.run:
        mpath = Path(args.run) / "metrics.json"
        if mpath.exists():
            m = json.loads(mpath.read_text(encoding="utf-8"))
            T = T if T is not None else m.get("temperature")
            tau = tau if tau is not None else m.get("threshold", {}).get("threshold")

    svc = DiagnosisService(args.ckpt, device=args.device, temperature=T,
                           threshold=tau, method=args.method,
                           aggregation=args.aggregation,
                           smooth_windows=args.smooth)
    res = svc.predict_file(args.file)

    probs = res["mean_probabilities"]
    order = np.argsort(probs)[::-1]
    print(f"\n文件: {args.file}")
    print(f"模型: {svc.describe()['model']}  温度 T={svc.temperature:.3f}  "
          f"阈值 τ={svc.threshold:.4f}")
    print(f"窗口数: {res['n_windows']}   高不确定窗口占比: "
          f"{res['high_uncertainty_ratio'] * 100:.1f}%")
    print("\n类别概率：")
    for i in order:
        print(f"  {svc.class_names[i]:16s} {probs[i] * 100:6.2f}%")
    print(f"\n诊断结论: {res['aggregate_prediction_name']}")
    print(f"预测熵  : {res['aggregate_entropy']:.4f} nats")
    print(f"系统判断: {res['aggregate_decision']}")

    if args.json:
        out = {
            "file": str(args.file),
            "model": svc.describe()["model"],
            "temperature": svc.temperature,
            "threshold": svc.threshold,
            "n_windows": res["n_windows"],
            "probabilities": {svc.class_names[i]: float(probs[i]) for i in order},
            "prediction": res["aggregate_prediction_name"],
            "entropy": float(res["aggregate_entropy"]),
            "high_uncertainty_ratio": float(res["high_uncertainty_ratio"]),
            "decision": res["aggregate_decision"],
        }
        Path(args.json).write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                   encoding="utf-8")
        print(f"\n结果已写入 {args.json}")


if __name__ == "__main__":
    main()
