"""Presentation-layer model adapters and durable diagnostic task orchestration.

Scientific inference and aggregation remain in windgear.service. This module only
validates inputs, schedules work, serializes results, and displays policy evidence.
"""
from __future__ import annotations

import hashlib
import json
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
STATE = HERE / "runtime"
RUNS = STATE / "runs"
MODEL = HERE / "assets/model/caresnet_ud_m5_best.pt"
METRICS = HERE / "assets/model/caresnet_ud_m5_metrics.json"
CLASSES = ["healthy", "broken", "missing_tooth", "root_crack", "wear"]
FINAL = {"COMPLETED", "FAILED", "CANCELLED"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def serial(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def save_run(run: dict) -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    path = RUNS / f"{run['run_id']}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(run, ensure_ascii=False, default=serial), encoding="utf-8")
    for attempt in range(20):
        try:
            tmp.replace(path)
            break
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.05)


def history() -> list[dict]:
    if not RUNS.exists():
        return []
    rows = []
    for path in sorted(RUNS.glob("*.json"), reverse=True):
        try:
            rows.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            continue
    return sorted(rows, key=lambda r: r.get("created_at", ""), reverse=True)


def read_record(path: Path) -> np.ndarray:
    from windgear.data.mat_io import load_signal
    arr = np.asarray(load_signal(path), dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] > 8 or arr.shape[1] < 4096:
        raise ValueError("信号必须是 1–8 通道，且至少 4096 个采样点")
    if not np.isfinite(arr).all():
        raise ValueError("信号含 NaN 或无穷值，请检查采集文件")
    return arr


def validated_input(signal: np.ndarray, sample_rate: float, channel: int) -> dict:
    if not np.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("请填写有效的正数采样率")
    if channel < 0 or channel >= signal.shape[0]:
        raise ValueError("所选通道不存在")
    rms = np.sqrt(np.mean(np.square(signal.astype(np.float64)), axis=1))
    if float(rms[channel]) < 1e-10:
        raise ValueError("所选通道接近常量，无法可靠诊断")
    return {"channels": int(signal.shape[0]), "samples": int(signal.shape[1]),
            "sample_rate_hz": float(sample_rate), "duration_s": signal.shape[1] / sample_rate,
            "selected_channel": int(channel), "rms": rms.tolist(),
            "peak": np.max(np.abs(signal), axis=1).tolist()}


class M5Adapter:
    model_id = "caresnet_ud_m5"
    model_version = "bundled-checkpoint"
    mode = "online_file"

    def available(self) -> bool:
        return MODEL.is_file() and METRICS.is_file()

    def schema(self) -> dict:
        return {"formats": [".npy", ".mat"], "min_samples": 4096,
                "required_channels": 1, "metadata": ["sample_rate_hz", "selected_channel"],
                "optional_metadata": ["rotational_speed_hz", "machine_parameters"],
                "note": "M5 只使用选定的单通道振动；采样率用于图轴，不参与模型计算。"}

    def load(self):
        if not self.available():
            raise FileNotFoundError("缺少 M5 权重或校准元数据；请恢复 showcase/assets/model 文件")
        from windgear.service import DiagnosisService
        params = json.loads(METRICS.read_text(encoding="utf-8"))
        service = DiagnosisService(MODEL, device="auto")
        service.model.eval()
        service.set_calibration(float(params["temperature"]), float(params["threshold"]["threshold"]))
        return service

    def validate(self, signal: np.ndarray, sample_rate: float, channel: int) -> dict:
        return validated_input(signal, sample_rate, channel)


class Phase25ReplayAdapter:
    model_id = "phase2_5_historical_replay"
    mode = "historical_replay"

    def available(self) -> bool:
        return (HERE.parent / "phase2_5_hier_soip/outputs/e3_record_aggregation.csv").is_file()

    def schema(self) -> dict:
        return {"input": "saved experimental artifacts", "online_inference": False,
                "per_record_agent_action": False}


class HierSOIPAdapter:
    model_id = "hier_soip"
    mode = "unavailable"

    def available(self) -> bool:
        return False

    def schema(self) -> dict:
        return {"interface_version": "1.0", "status": "awaiting verified research export"}


class TaskManager:
    """One background task per input fingerprint; Streamlit reruns only read state."""

    def __init__(self):
        self.lock = threading.RLock()
        self.tasks: dict[str, dict] = {}
        self.cancel_flags: dict[str, threading.Event] = {}
        self.active_keys: dict[str, str] = {}

    def start(self, signal: np.ndarray, metadata: dict, name: str, source: str) -> str:
        digest = hashlib.sha256(np.ascontiguousarray(signal).tobytes() +
                                json.dumps(metadata, sort_keys=True).encode()).hexdigest()
        with self.lock:
            prior = self.active_keys.get(digest)
            if prior and self.tasks[prior]["state"] not in FINAL:
                return prior
            run_id = uuid.uuid4().hex
            run = {"schema_version": "1.0", "run_id": run_id, "created_at": utc_now(),
                   "state": "IDLE", "progress": 0.0, "model_id": M5Adapter.model_id,
                   "model_version": M5Adapter.model_version, "input_id": name,
                   "input_metadata": {**metadata, "source": source}, "window_predictions": [],
                   "record_probabilities": None, "predicted_class": None,
                   "predictive_uncertainty": None, "parameter_uncertainty": None,
                   "branch_disagreement": None, "record_risk": None, "warnings": [],
                   "agent_action": None, "decision_evidence": [], "processing_time": None,
                   "limitations": ["M5 历史模型；非 Phase 2.5", "采样率与转速不参与 M5 推理",
                                   "记录级接受规则沿用 M5 原服务；未做工业部署验证"],
                   "events": [], "error": None, "review": None}
            self.tasks[run_id] = run
            self.cancel_flags[run_id] = threading.Event()
            self.active_keys[digest] = run_id
            save_run(run)
        thread = threading.Thread(target=self._execute, args=(run_id, signal.copy()), daemon=True)
        thread.start()
        return run_id

    def validation_failure(self, name: str, reason: str, source: str) -> str:
        run_id = uuid.uuid4().hex
        warning = {"timestamp": utc_now(), "category": "DATA_QUALITY", "severity": "ERROR",
                   "evidence": reason, "record_id": name, "model_version": M5Adapter.model_version,
                   "status": "OPEN", "recommended_action": "检查文件格式、通道和有效采样点后重新上传"}
        run = {"schema_version": "1.0", "run_id": run_id, "created_at": utc_now(),
               "state": "FAILED", "progress": 0.0, "model_id": M5Adapter.model_id,
               "model_version": M5Adapter.model_version, "input_id": name,
               "input_metadata": {"source": source}, "window_predictions": [],
               "record_probabilities": None, "predicted_class": None,
               "predictive_uncertainty": None, "parameter_uncertainty": None,
               "branch_disagreement": None, "record_risk": None, "warnings": [warning],
               "agent_action": None, "decision_evidence": [], "processing_time": None,
               "limitations": [], "events": [{"time": utc_now(), "state": "FAILED", "progress": 0}],
               "error": reason, "review": None}
        with self.lock:
            self.tasks[run_id] = run
            save_run(run)
        return run_id

    def get(self, run_id: str) -> dict | None:
        with self.lock:
            task = self.tasks.get(run_id)
            if task is not None:
                return json.loads(json.dumps(task, default=serial))
        path = RUNS / f"{run_id}.json"
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
        return None

    def cancel(self, run_id: str) -> bool:
        with self.lock:
            task = self.tasks.get(run_id)
            if not task or task["state"] in FINAL:
                return False
            self.cancel_flags[run_id].set()
            return True

    def annotate(self, run_id: str, review: dict) -> None:
        with self.lock:
            run = self.tasks.get(run_id) or self.get(run_id)
            if not run:
                raise KeyError(run_id)
            run["review"] = {**review, "timestamp": utc_now(), "source": "human_annotation"}
            self.tasks[run_id] = run
            save_run(run)

    def acknowledge(self, run_id: str, index: int) -> None:
        with self.lock:
            run = self.tasks.get(run_id) or self.get(run_id)
            run["warnings"][index]["status"] = "ACKNOWLEDGED"
            run["warnings"][index]["acknowledged_at"] = utc_now()
            self.tasks[run_id] = run
            save_run(run)

    def _update(self, run_id: str, state: str, progress: float | None = None, **fields) -> None:
        with self.lock:
            run = self.tasks[run_id]
            run["state"] = state
            if progress is not None:
                run["progress"] = progress
            run.update(fields)
            run["events"].append({"time": utc_now(), "state": state,
                                  "progress": run["progress"]})
            save_run(run)

    def _execute(self, run_id: str, signal: np.ndarray) -> None:
        started = time.monotonic()
        try:
            run = self.get(run_id)
            meta = run["input_metadata"]
            self._update(run_id, "VALIDATING", 0.02)
            M5Adapter().validate(signal, meta["sample_rate_hz"], meta["selected_channel"])
            if self.cancel_flags[run_id].is_set():
                self._update(run_id, "CANCELLED", processing_time=time.monotonic()-started)
                return
            self._update(run_id, "PROCESSING", 0.06)
            svc = M5Adapter().load()
            from windgear.data.windowing import make_windows
            from windgear.uncertainty.scores import entropy_from_probs
            from windgear.uncertainty.decision import DECISION_ACCEPT
            channel = signal[meta["selected_channel"]]
            windows = make_windows(channel, svc.window_length, svc.window_stride,
                                   max_windows=200, normalize="none")
            n_possible = max(1, (len(channel)-svc.window_length)//svc.window_stride+1)
            starts = np.arange(n_possible)*svc.window_stride
            if n_possible > 200:
                starts = np.unique(np.linspace(0, n_possible-1, 200).round().astype(int)*svc.window_stride)
            chunks = []
            n = len(windows)
            self._update(run_id, "INFERRING", 0.1, total_windows=n)
            for offset in range(0, n, 16):
                if self.cancel_flags[run_id].is_set():
                    self._update(run_id, "CANCELLED", processing_time=time.monotonic()-started)
                    return
                out = svc.predict_windows(windows[offset:offset+16])
                chunks.append(out)
                batch = [{"window_index": offset+i,
                          "sample_start": int(starts[offset+i]),
                          "probabilities": out["probabilities"][i].tolist(),
                          "predicted_class": svc.class_names[int(out["predictions"][i])],
                          "entropy": float(out["entropy"][i]),
                          "epistemic_score": float(out["epistemic_uncertainty"][i])
                          if "epistemic_uncertainty" in out else None}
                         for i in range(len(out["probabilities"]))]
                with self.lock:
                    self.tasks[run_id]["window_predictions"].extend(batch)
                    self.tasks[run_id]["processed_windows"] = offset + len(batch)
                self._update(run_id, "INFERRING", 0.1 + 0.75*(offset+len(batch))/n)
            self._update(run_id, "ASSESSING_RISK", 0.9)
            probabilities = np.concatenate([c["probabilities"] for c in chunks])
            uncertainty = np.concatenate([c["uncertainty"] for c in chunks])
            probabilities = svc._smooth(probabilities, uncertainty)
            record_p = svc._gated_aggregate(probabilities, uncertainty)
            entropy = float(entropy_from_probs(record_p[None, :])[0])
            high_ratio = float(np.mean(uncertainty > svc.threshold))
            accepted = entropy <= svc.threshold and high_ratio <= 0.2
            pred = svc.class_names[int(record_p.argmax())]
            warnings = []
            def warning(category, severity, evidence, action):
                warnings.append({"timestamp": utc_now(), "category": category,
                                 "severity": severity, "evidence": evidence,
                                 "record_id": run["input_id"], "model_version": M5Adapter.model_version,
                                 "status": "OPEN", "recommended_action": action})
            if pred != "healthy":
                warning("EQUIPMENT_FAULT", "WARNING", f"M5 预测 {pred}，记录概率 {record_p.max():.3f}", "安排人工核验")
            if not accepted:
                warning("DIAGNOSTIC_RELIABILITY", "WARNING",
                        f"记录熵 {entropy:.3f}；高熵窗口比例 {high_ratio:.1%}；M5 阈值 {svc.threshold:.3f}",
                        "人工复核；当前无可执行复测后端")
            # M5 only implements ACCEPT/REVIEW; it has no validated reassessment tool.
            action = "ACCEPT" if accepted else "HUMAN_REVIEW"
            self._update(run_id, "COMPLETED", 1.0, record_probabilities=record_p.tolist(),
                         predicted_class=pred,
                         predictive_uncertainty={"record_entropy": entropy,
                                                 "high_uncertainty_window_ratio": high_ratio,
                                                 "mean_epistemic_score": float(np.mean(np.concatenate(
                                                     [c["epistemic_uncertainty"] for c in chunks])))
                                                 if "epistemic_uncertainty" in chunks[0] else None},
                         warnings=warnings, agent_action=action,
                         decision_evidence=[f"M5 记录熵 {entropy:.3f} (阈值 {svc.threshold:.3f})",
                                            f"高熵窗口比例 {high_ratio:.1%} (阈值 20%)"],
                         processing_time=time.monotonic()-started)
        except Exception as exc:
            self._update(run_id, "FAILED", error=f"{type(exc).__name__}: {exc}",
                         processing_time=time.monotonic()-started)
