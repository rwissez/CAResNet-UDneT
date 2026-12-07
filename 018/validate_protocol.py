"""Protocol checks for the 018 staged experiment."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]

def main() -> None:
    required = [ROOT / "014", ROOT / "014/outputs/gate/comparison.csv",
                ROOT / "data/wt_split", ROOT / "012/outputs/audit/files.csv"]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise SystemExit("missing required 014/data artifacts:\n" + "\n".join(missing))
    splits = {p.name: len(list(p.glob("*/*.MAT")))
              for p in (ROOT / "data/wt_split").iterdir() if p.is_dir()}
    expected = {"train": 20, "calib": 5, "test": 5, "test_ood": 10}
    if splits != expected:
        raise SystemExit(f"unexpected speed split: {splits}, expected {expected}")
    out = ROOT / "018/outputs"
    out.mkdir(parents=True, exist_ok=True)
    (out / "protocol_check.json").write_text(json.dumps({
        "status": "ready",
        "baseline_014_preserved": True,
        "split": splits,
        "fit_policy": "OOF train files only; calib for selection/calibration; test/OOD evaluation only",
        "gate_policy": "train only after independent physical evidence validation",
    }, indent=2), encoding="utf-8")
    print(json.dumps({"status": "ready", "split": splits}, indent=2))

if __name__ == "__main__":
    main()
