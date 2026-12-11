"""SQLite + JSON diagnostic report store with explicit signal retention & human review."""
from __future__ import annotations

import json
import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from workstation import DEFAULT_DB_PATH, LEGACY_RUNS_DIR, REPORTS_DIR, RETAINED_SIGNALS_DIR

STORAGE_DISCARD = "discard_after_session"
STORAGE_RETAIN_LOCAL = "retain_local"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(type(obj).__name__)


def build_workstation_record(
    backend_report: dict[str, Any],
    upload_name: str,
    source_type: str,
    channel_map: tuple[int, int] | list[int],
    calibration_version: str,
    storage_policy: str = STORAGE_DISCARD,
    retained_signal_path: str | None = None,
    created_utc: str | None = None,
    human_review: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Wrap an unmodified backend InferenceReport dict alongside separate frontend metadata."""
    return {
        "workstation_schema_version": "1.0.0",
        "run_id": backend_report["run_id"],
        "backend_report": backend_report,
        "frontend_metadata": {
            "created_utc": created_utc or utc_now_iso(),
            "upload_name": upload_name,
            "source_type": source_type,
            "channel_map": [int(c) for c in channel_map],
            "calibration_version": calibration_version,
            "storage_policy": storage_policy,
            "retained_signal_path": retained_signal_path,
        },
        "human_review": human_review or {
            "status": "PENDING" if backend_report.get("agent_action") == "HUMAN_REVIEW" else "NOT_REQUIRED",
            "label": None,
            "note": "",
            "reviewer": "",
            "reviewed_utc": None,
        },
    }


class ReportStore:
    """Durable SQLite metadata index + JSON structured report repository."""

    def __init__(
        self,
        db_path: Path | str = DEFAULT_DB_PATH,
        reports_dir: Path | str = REPORTS_DIR,
        retained_dir: Path | str = RETAINED_SIGNALS_DIR,
    ) -> None:
        self.db_path = Path(db_path)
        self.reports_dir = Path(reports_dir)
        self.retained_dir = Path(retained_dir)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.retained_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS diagnostic_records (
                    run_id TEXT PRIMARY KEY,
                    created_utc TEXT NOT NULL,
                    upload_name TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    sample_rate_hz INTEGER NOT NULL,
                    rotational_speed_hz REAL NOT NULL,
                    speed_regime_status TEXT NOT NULL,
                    duration_sec REAL NOT NULL,
                    n_windows INTEGER NOT NULL,
                    model_id TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    adapter_version TEXT NOT NULL,
                    calibration_version TEXT NOT NULL,
                    predicted_class TEXT NOT NULL,
                    initial_action TEXT NOT NULL,
                    final_action TEXT NOT NULL,
                    reassessment_executed INTEGER NOT NULL,
                    record_entropy REAL NOT NULL,
                    record_epistemic_mi REAL NOT NULL,
                    window_snr_z_q10 REAL NOT NULL,
                    expected_cost_q90 REAL NOT NULL,
                    processing_total_sec REAL NOT NULL,
                    warnings_json TEXT NOT NULL,
                    review_status TEXT NOT NULL,
                    review_label TEXT,
                    review_note TEXT,
                    review_utc TEXT,
                    storage_policy TEXT NOT NULL,
                    retained_signal_path TEXT,
                    report_json_path TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def save_diagnosis(
        self,
        backend_report: dict[str, Any],
        upload_name: str,
        source_type: str,
        channel_map: tuple[int, int] | list[int],
        calibration_version: str,
        storage_policy: str = STORAGE_DISCARD,
        source_file_for_retention: str | Path | None = None,
        created_utc: str | None = None,
        human_review: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Persist full report JSON and index record in SQLite."""
        run_id = str(backend_report["run_id"])
        retained_path: str | None = None

        if storage_policy == STORAGE_RETAIN_LOCAL and source_file_for_retention is not None:
            src = Path(source_file_for_retention)
            if src.is_file():
                dst = self.retained_dir / f"{run_id}{src.suffix.lower()}"
                if src.resolve() != dst.resolve():
                    shutil.copy2(src, dst)
                retained_path = str(dst)
        elif storage_policy == STORAGE_DISCARD and source_type == "existing_local_file" and source_file_for_retention:
            # Explicit reference-only link for local benchmark files without duplicating 460MB files
            retained_path = str(Path(source_file_for_retention))

        record = build_workstation_record(
            backend_report=backend_report,
            upload_name=upload_name,
            source_type=source_type,
            channel_map=channel_map,
            calibration_version=calibration_version,
            storage_policy=storage_policy,
            retained_signal_path=retained_path,
            created_utc=created_utc,
            human_review=human_review,
        )

        report_path = self.reports_dir / f"{run_id}.json"
        tmp_path = report_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(record, ensure_ascii=False, default=json_default, indent=2), encoding="utf-8")
        tmp_path.replace(report_path)

        inp = backend_report.get("input_metadata", {})
        wp = backend_report.get("window_predictions", {})
        pu = backend_report.get("predictive_uncertainty", {})
        pau = backend_report.get("parameter_uncertainty", {})
        rk = backend_report.get("record_risk", {})
        de = backend_report.get("decision_evidence", {})
        pt = backend_report.get("processing_time", {})
        fm = record["frontend_metadata"]
        hr = record["human_review"]

        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO diagnostic_records (
                    run_id, created_utc, upload_name, source_type, sample_rate_hz,
                    rotational_speed_hz, speed_regime_status, duration_sec, n_windows,
                    model_id, model_version, adapter_version, calibration_version,
                    predicted_class, initial_action, final_action, reassessment_executed,
                    record_entropy, record_epistemic_mi, window_snr_z_q10, expected_cost_q90,
                    processing_total_sec, warnings_json, review_status, review_label,
                    review_note, review_utc, storage_policy, retained_signal_path, report_json_path
                ) VALUES (
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?, ?
                )
                """,
                (
                    run_id,
                    fm["created_utc"],
                    fm["upload_name"],
                    fm["source_type"],
                    int(inp.get("sample_rate_hz", 0)),
                    float(inp.get("rotational_speed_hz", 0.0)),
                    str(inp.get("speed_regime_status", "")),
                    float(inp.get("duration_sec", 0.0)),
                    int(wp.get("n_windows", 0)),
                    str(backend_report.get("model_id", "")),
                    str(backend_report.get("model_version", "")),
                    str(backend_report.get("adapter_version", "")),
                    str(calibration_version),
                    str(backend_report.get("predicted_class", "")),
                    str(de.get("selected_action", backend_report.get("agent_action", ""))),
                    str(backend_report.get("agent_action", "")),
                    1 if de.get("reassessment_executed") else 0,
                    float(pu.get("record_entropy_H_r", 0.0)),
                    float(pau.get("record_epistemic_mi_U_epi_r", 0.0)),
                    float(pau.get("window_snr_z_q10", 0.0)),
                    float(rk.get("epistemic_q90_cost_R_acc_q90", 0.0)),
                    float(pt.get("total_sec", 0.0)),
                    json.dumps(backend_report.get("warnings", []), ensure_ascii=False),
                    str(hr["status"]),
                    hr["label"],
                    hr["note"],
                    hr["reviewed_utc"],
                    fm["storage_policy"],
                    fm["retained_signal_path"],
                    str(report_path),
                ),
            )
            conn.commit()
        return record

    def import_legacy_final_runs(self, legacy_dir: Path | str = LEGACY_RUNS_DIR) -> int:
        """Import any existing v2 `final_*.json` runs from legacy runtime/runs into SQLite."""
        ldir = Path(legacy_dir)
        if not ldir.exists():
            return 0
        imported = 0
        for p in sorted(ldir.glob("final_*.json")):
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                rid = str(raw["run_id"])
                if self.get_record_meta(rid) is not None:
                    continue
                self.save_diagnosis(
                    backend_report={k: v for k, v in raw.items() if k not in ("frontend_timestamp_utc", "frontend_upload_name")},
                    upload_name=str(raw.get("frontend_upload_name") or raw.get("input_metadata", {}).get("recording_id", p.name)),
                    source_type="legacy_final_import",
                    channel_map=[0, 1],
                    calibration_version="node_wise_no_bias_v2",
                    storage_policy=STORAGE_DISCARD,
                    created_utc=raw.get("frontend_timestamp_utc"),
                )
                imported += 1
            except Exception:
                continue
        return imported

    def get_record_meta(self, run_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM diagnostic_records WHERE run_id = ?", (run_id,)).fetchone()
        return dict(row) if row is not None else None

    def get_record(self, run_id: str) -> dict[str, Any] | None:
        meta = self.get_record_meta(run_id)
        if meta is None:
            return None
        rpath = Path(meta["report_json_path"])
        if not rpath.is_file():
            return None
        data = json.loads(rpath.read_text(encoding="utf-8"))
        # Sync SQLite review fields cleanly in case DB updated
        data["human_review"] = {
            "status": meta["review_status"],
            "label": meta["review_label"],
            "note": meta["review_note"] or "",
            "reviewed_utc": meta["review_utc"],
        }
        return data

    def list_records(
        self,
        search_text: str = "",
        predicted_class: str = "ALL",
        final_action: str = "ALL",
        review_status: str = "ALL",
        speed_regime: str = "ALL",
        limit: int = 500,
    ) -> pd.DataFrame:
        clauses = ["1=1"]
        params: list[Any] = []
        if search_text.strip():
            clauses.append("(upload_name LIKE ? OR run_id LIKE ?)")
            like = f"%{search_text.strip()}%"
            params.extend([like, like])
        if predicted_class != "ALL":
            clauses.append("predicted_class = ?")
            params.append(predicted_class)
        if final_action != "ALL":
            clauses.append("final_action = ?")
            params.append(final_action)
        if review_status != "ALL":
            clauses.append("review_status = ?")
            params.append(review_status)
        if speed_regime == "HIGH_SPEED":
            clauses.append("rotational_speed_hz > 35.0")
        elif speed_regime == "DEV_SPEED":
            clauses.append("rotational_speed_hz <= 35.0")

        sql = f"SELECT * FROM diagnostic_records WHERE {' AND '.join(clauses)} ORDER BY created_utc DESC LIMIT ?"
        params.append(int(limit))
        with self._connect() as conn:
            df = pd.read_sql_query(sql, conn, params=params)
        return df

    def save_human_review(self, run_id: str, label: str, note: str) -> dict[str, Any]:
        """Persist engineer annotation without mutating unmodified backend_report."""
        rec = self.get_record(run_id)
        if rec is None:
            raise KeyError(f"Unknown run_id: {run_id}")
        ts = utc_now_iso()
        rec["human_review"] = {
            "status": "REVIEWED",
            "label": label,
            "note": note.strip(),
            "reviewed_utc": ts,
        }
        rpath = Path(self.get_record_meta(run_id)["report_json_path"])
        rpath.write_text(json.dumps(rec, ensure_ascii=False, default=json_default, indent=2), encoding="utf-8")
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE diagnostic_records
                SET review_status = 'REVIEWED', review_label = ?, review_note = ?, review_utc = ?
                WHERE run_id = ?
                """,
                (label, note.strip(), ts, run_id),
            )
            conn.commit()
        return rec

    def delete_retained_signal(self, run_id: str) -> None:
        meta = self.get_record_meta(run_id)
        if not meta:
            return
        sig_p = meta.get("retained_signal_path")
        if sig_p and meta.get("storage_policy") == STORAGE_RETAIN_LOCAL:
            Path(sig_p).unlink(missing_ok=True)
        with self._connect() as conn:
            conn.execute(
                "UPDATE diagnostic_records SET storage_policy = ?, retained_signal_path = NULL WHERE run_id = ?",
                (STORAGE_DISCARD, run_id),
            )
            conn.commit()
        rec = self.get_record(run_id)
        if rec is not None:
            rec["frontend_metadata"]["storage_policy"] = STORAGE_DISCARD
            rec["frontend_metadata"]["retained_signal_path"] = None
            Path(meta["report_json_path"]).write_text(
                json.dumps(rec, ensure_ascii=False, default=json_default, indent=2), encoding="utf-8"
            )

    def dashboard_summary(self) -> dict[str, Any]:
        df = self.list_records(limit=1000)
        if df.empty:
            return {
                "total_records": 0,
                "fault_counts": {},
                "action_counts": {},
                "reassessed_count": 0,
                "pending_review_count": 0,
                "high_speed_count": 0,
                "recent_df": df,
                "reassessed_df": df,
                "human_review_df": df,
            }
        return {
            "total_records": int(len(df)),
            "fault_counts": df["predicted_class"].value_counts().to_dict(),
            "action_counts": df["final_action"].value_counts().to_dict(),
            "reassessed_count": int((df["reassessment_executed"] == 1).sum()),
            "pending_review_count": int(((df["final_action"] == "HUMAN_REVIEW") & (df["review_status"] != "REVIEWED")).sum()),
            "high_speed_count": int((df["rotational_speed_hz"] > 35.0).sum()),
            "recent_df": df.head(10),
            "reassessed_df": df[df["reassessment_executed"] == 1],
            "human_review_df": df[df["final_action"] == "HUMAN_REVIEW"],
        }

    def export_report_json(self, run_id: str) -> str:
        rec = self.get_record(run_id)
        if rec is None:
            raise KeyError(f"Unknown run_id: {run_id}")
        return json.dumps(rec, ensure_ascii=False, default=json_default, indent=2)
