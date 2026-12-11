"""Stage C verification: SQLite persistence, filters, comparison, human review non-mutation, JSON export."""
from __future__ import annotations

import json
from pathlib import Path
import sys

SHOWCASE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = SHOWCASE_DIR.parent
for p in (str(SHOWCASE_DIR), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from workstation.backend_service import run_diagnosis_from_file  # noqa: E402
from workstation.report_store import ReportStore, STORAGE_DISCARD, STORAGE_RETAIN_LOCAL  # noqa: E402


def test_stage_c_history_persistence_review_and_export(tmp_path):
    store = ReportStore(tmp_path / "hist.db", tmp_path / "reports", tmp_path / "retained")
    npy_path = REPO_ROOT / "FINAL_RESEARCH_STAGE/examples/W2_25_10s_real.npy"

    rec1, _ = run_diagnosis_from_file(
        file_path=npy_path,
        upload_name="W2_25_run1.npy",
        source_type="uploaded_file",
        speed_hz=25.0,
        sample_rate=48000,
        storage_policy=STORAGE_RETAIN_LOCAL,
        store=store,
    )
    rid1 = rec1["run_id"]
    assert Path(rec1["frontend_metadata"]["retained_signal_path"]).is_file()

    # Fake a second run with different speed regime metadata via direct save_diagnosis reusing real backend payload
    rep2 = json.loads(json.dumps(rec1["backend_report"]))
    rep2["run_id"] = "run_high_speed_demo"
    rep2["input_metadata"]["rotational_speed_hz"] = 45.0
    rep2["agent_action"] = "HUMAN_REVIEW"
    store.save_diagnosis(
        backend_report=rep2,
        upload_name="R2_45_demo.MAT",
        source_type="existing_local_file",
        channel_map=(0, 1),
        calibration_version="node_wise_no_bias_v2",
        storage_policy=STORAGE_DISCARD,
    )

    df_all = store.list_records()
    assert len(df_all) == 2
    assert len(store.list_records(search_text="W2_25")) == 1
    assert len(store.list_records(final_action="HUMAN_REVIEW", speed_regime="HIGH_SPEED")) == 1
    assert len(store.list_records(review_status="PENDING")) == 1

    # Human review must not mutate backend_report
    orig_backend = json.loads(json.dumps(rec1["backend_report"]))
    updated = store.save_human_review("run_high_speed_demo", "root_crack", "Verified sideband impact.")
    assert updated["human_review"]["status"] == "REVIEWED"
    assert updated["human_review"]["label"] == "root_crack"
    reloaded1 = store.get_record(rid1)
    assert reloaded1["backend_report"] == orig_backend

    # JSON export integrity
    exported = json.loads(store.export_report_json("run_high_speed_demo"))
    assert exported["run_id"] == "run_high_speed_demo"
    assert exported["human_review"]["note"] == "Verified sideband impact."
    assert set(["backend_report", "frontend_metadata", "human_review"]).issubset(exported.keys())

    # Delete retained signal cleanly
    store.delete_retained_signal(rid1)
    assert store.get_record(rid1)["frontend_metadata"]["storage_policy"] == STORAGE_DISCARD
    assert store.get_record(rid1)["frontend_metadata"]["retained_signal_path"] is None
