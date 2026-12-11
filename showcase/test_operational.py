"""Real-data operational smoke test; run with python showcase/test_operational.py."""
import json
import time
import tempfile
from pathlib import Path

import numpy as np
from scipy.io import savemat
import diagnosis_platform as platform

from diagnosis_platform import (CLASSES, M5Adapter, TaskManager, history,
                                read_record, validated_input)

HERE = Path(__file__).resolve().parent


def main():
    test_dir = tempfile.TemporaryDirectory()
    platform.RUNS = Path(test_dir.name)
    assert M5Adapter().available()
    x = read_record(HERE / "assets/demo_data/wear__W1_35.npy")
    meta = validated_input(x, 12000, 0)
    meta["rotational_speed_hz"] = 35.0
    mgr = TaskManager()
    rid = mgr.start(x, meta, "wear__W1_35.npy", "bundled_record")
    assert mgr.start(x, meta, "wear__W1_35.npy", "bundled_record") == rid
    start = time.monotonic()
    while time.monotonic() - start < 120:
        run = mgr.get(rid)
        if run["state"] in {"COMPLETED", "FAILED", "CANCELLED"}:
            break
        time.sleep(0.5)
    assert run["state"] == "COMPLETED", run.get("error")
    assert run["model_id"] == "caresnet_ud_m5"
    assert len(run["window_predictions"]) > 1
    assert len(run["record_probabilities"]) == len(CLASSES)
    assert abs(sum(run["record_probabilities"]) - 1) < 1e-5
    assert all(abs(sum(w["probabilities"]) - 1) < 1e-5 for w in run["window_predictions"])
    assert run["agent_action"] in {"ACCEPT", "HUMAN_REVIEW"}
    assert any(r["run_id"] == rid for r in history())
    mgr.annotate(rid, {"label": "未判定", "note": "smoke test"})
    assert mgr.get(rid)["review"]["source"] == "human_annotation"
    for i in range(len(run["warnings"])):
        mgr.acknowledge(rid, i)
    assert all(w["status"] == "ACKNOWLEDGED" for w in mgr.get(rid)["warnings"])
    original = M5Adapter().load().predict_signal(x[0])
    # M5 uncertainty forward samples noise, so separate calls are close, not bitwise equal.
    assert np.allclose(run["record_probabilities"], original["mean_probabilities"], atol=0.02)
    with tempfile.TemporaryDirectory() as folder:
        mat = Path(folder) / "two_channel.MAT"
        savemat(mat, {"vibration": np.vstack([x[0, :8192], x[0, :8192]*0.5])})
        both = read_record(mat)
        assert both.shape == (2, 8192)
        assert validated_input(both, 12000, 1)["selected_channel"] == 1
    fail_id = mgr.validation_failure("bad.npy", "NaN in signal", "uploaded_file")
    assert mgr.get(fail_id)["warnings"][0]["category"] == "DATA_QUALITY"
    cancel_id = mgr.start(x[:, :8192], meta, "cancel_test.npy", "bundled_record")
    assert mgr.cancel(cancel_id)
    for _ in range(80):
        if mgr.get(cancel_id)["state"] == "CANCELLED":
            break
        time.sleep(0.25)
    assert mgr.get(cancel_id)["state"] == "CANCELLED"
    saved_model = platform.MODEL
    platform.MODEL = HERE / "assets/model/absent.pt"
    try:
        assert not M5Adapter().available()
        try:
            M5Adapter().load()
        except FileNotFoundError as exc:
            assert "M5" in str(exc)
        else:
            raise AssertionError("missing model was accepted")
    finally:
        platform.MODEL = saved_model
    print(json.dumps({"state": run["state"], "run_id": rid,
                      "windows": len(run["window_predictions"]),
                      "prediction": run["predicted_class"],
                      "action": run["agent_action"],
                      "warnings": len(run["warnings"]),
                      "processing_time": run["processing_time"]}, ensure_ascii=False))
    test_dir.cleanup()


if __name__ == "__main__":
    main()
