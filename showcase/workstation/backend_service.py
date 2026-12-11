"""Thin frontend-to-backend integration layer wrapping frozen WindGearBackendAdapter v2.1.0."""
from __future__ import annotations

from collections import OrderedDict
import json
from pathlib import Path
import sys
from typing import Any, Callable

import numpy as np
import torch

from workstation import BUNDLE_DIR, REPO_ROOT
from workstation.report_store import ReportStore, STORAGE_DISCARD

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "phase3_unified_diagnosis") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "phase3_unified_diagnosis"))

from FINAL_RESEARCH_STAGE.windgear_backend_adapter import ADAPTER_VERSION, WindGearBackendAdapter  # noqa: E402
from inference_pkg.preprocessing import BANDS, load_raw_signal_and_metadata  # noqa: E402

_ADAPTER_SINGLETON: WindGearBackendAdapter | None = None
_SIGNAL_CACHE: OrderedDict[tuple[Any, ...], np.ndarray] = OrderedDict()
_MAX_CACHED_SIGNALS = 2


def _build_adapter() -> WindGearBackendAdapter:
    return WindGearBackendAdapter(bundle_dir=BUNDLE_DIR, device="auto")


try:
    import streamlit as _st  # noqa: E402

    @_st.cache_resource(show_spinner="正在加载冻结 WindGear v2.0.0 诊断模型包...")
    def _get_streamlit_cached_adapter() -> WindGearBackendAdapter:
        return _build_adapter()
except Exception:  # pragma: no cover - CLI / pytest fallback without streamlit
    _get_streamlit_cached_adapter = None


def get_backend_adapter() -> WindGearBackendAdapter:
    """Return a single cached WindGearBackendAdapter across Streamlit reruns and CLI calls."""
    global _ADAPTER_SINGLETON
    if _get_streamlit_cached_adapter is not None:
        try:
            return _get_streamlit_cached_adapter()
        except Exception:
            pass
    if _ADAPTER_SINGLETON is None:
        _ADAPTER_SINGLETON = _build_adapter()
    return _ADAPTER_SINGLETON


def validate_inputs(
    filename: str,
    speed_hz: float,
    sample_rate: int | None,
    channel_a: int,
    channel_b: int,
) -> None:
    """Explicit frontend input validation before invoking the research backend."""
    if not filename:
        raise ValueError("请选择或上传振动文件（.mat / .npy / .npz / .csv）。")
    suf = Path(filename).suffix.lower()
    if suf not in (".mat", ".npy", ".npz", ".csv", ".txt"):
        raise ValueError(f"不支持的文件格式 {suf}；当前仅支持 .mat, .npy, .npz, .csv。")
    if not np.isfinite(speed_hz) or float(speed_hz) <= 0.0:
        raise ValueError("必须提供大于 0 的转速 speed_hz (Hz)；原始信号不含转速键相解码。")
    if channel_a < 0 or channel_b < 0 or channel_a == channel_b:
        raise ValueError(f"必须选择两个不同的非负振动通道（当前: CH{channel_a}, CH{channel_b}）。")
    if suf in (".npy", ".csv", ".txt"):
        if sample_rate is None or int(sample_rate) <= 2 * BANDS[-1][1]:
            raise ValueError(f"{suf} 文件缺少内置采样率元数据，请填写大于 {2 * BANDS[-1][1]} Hz 的采样率。")
    elif sample_rate is not None and int(sample_rate) > 0 and int(sample_rate) <= 2 * BANDS[-1][1]:
        raise ValueError(f"采样率必须大于 {2 * BANDS[-1][1]} Hz（最高分析带 6300 Hz 的奈奎斯特下限）。")


def cache_signal_in_memory(
    run_id: str,
    raw_2ch: np.ndarray,
    channel_map: tuple[int, int],
) -> None:
    """Keep bounded LRU of loaded 2-ch float32 signals so linked window inspection is instant."""
    key = ("run", run_id, tuple(channel_map))
    _SIGNAL_CACHE[key] = np.ascontiguousarray(raw_2ch, dtype=np.float32)
    _SIGNAL_CACHE.move_to_end(key)
    while len(_SIGNAL_CACHE) > _MAX_CACHED_SIGNALS:
        _SIGNAL_CACHE.popitem(last=False)


def get_signal_for_record(record: dict[str, Any]) -> np.ndarray | None:
    """Retrieve 2-ch signal [T, 2] from bounded RAM cache or retained/local file path."""
    run_id = str(record["run_id"])
    fm = record.get("frontend_metadata", {})
    inp = record.get("backend_report", {}).get("input_metadata", {})
    ch_map = tuple(fm.get("channel_map") or [0, 1])
    key = ("run", run_id, ch_map)
    if key in _SIGNAL_CACHE:
        _SIGNAL_CACHE.move_to_end(key)
        return _SIGNAL_CACHE[key]

    sig_path = fm.get("retained_signal_path")
    if sig_path and Path(sig_path).is_file():
        raw_2ch, _ = load_raw_signal_and_metadata(
            sig_path,
            sample_rate=int(inp["sample_rate_hz"]),
            speed_hz=float(inp["rotational_speed_hz"]),
            channel_map=ch_map,
        )
        cache_signal_in_memory(run_id, raw_2ch, ch_map)
        return raw_2ch
    return None


def run_diagnosis_from_file(
    file_path: str | Path,
    upload_name: str,
    source_type: str,
    speed_hz: float,
    sample_rate: int | None,
    channel_map: tuple[int, int] = (0, 1),
    m_samples: int = 128,
    seed: int = 0,
    storage_policy: str = STORAGE_DISCARD,
    store: ReportStore | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    """Validate inputs, run actual WindGearBackendAdapter inference, cache signal, and persist report."""
    import time as _time
    t_start = _time.perf_counter()
    validate_inputs(upload_name, speed_hz, sample_rate, channel_map[0], channel_map[1])
    fs_arg = int(sample_rate) if (sample_rate is not None and int(sample_rate) > 0) else None

    print(f"[WindGear UI] Loading signal {upload_name}...", file=sys.stderr, flush=True)
    raw_2ch, _ = load_raw_signal_and_metadata(
        file_path, sample_rate=fs_arg, speed_hz=float(speed_hz), channel_map=channel_map
    )
    print(f"[WindGear UI] Loaded {upload_name} shape={raw_2ch.shape} in {_time.perf_counter()-t_start:.2f}s", file=sys.stderr, flush=True)
    adapter = get_backend_adapter()
    backend_report = adapter.diagnose_file(
        file_path=file_path,
        speed_hz=float(speed_hz),
        sample_rate=fs_arg,
        channel_map=list(channel_map),
        m_samples=int(m_samples),
        seed=int(seed),
        progress_cb=progress_cb,
    )
    print(f"[WindGear UI] Backend diagnose_file finished for {upload_name} in {_time.perf_counter()-t_start:.2f}s", file=sys.stderr, flush=True)

    cal_cfg = adapter.engine.cal_cfg
    cal_ver = str(cal_cfg.get("calibration_version", "node_wise_no_bias_v2"))
    active_store = store or ReportStore()
    record = active_store.save_diagnosis(
        backend_report=backend_report,
        upload_name=upload_name,
        source_type=source_type,
        channel_map=channel_map,
        calibration_version=cal_ver,
        storage_policy=storage_policy,
        source_file_for_retention=file_path,
    )
    cache_signal_in_memory(record["run_id"], raw_2ch, channel_map)
    return record, raw_2ch


def get_system_metadata() -> dict[str, Any]:
    """Read live frozen bundle manifest, calibration, policy, and device status."""
    manifest = json.loads((BUNDLE_DIR / "artifact_manifest.json").read_text(encoding="utf-8"))
    model_cfg = json.loads((BUNDLE_DIR / "model_config_v2.json").read_text(encoding="utf-8"))
    cal_cfg = json.loads((BUNDLE_DIR / "calibration_v2.json").read_text(encoding="utf-8"))
    policy_cfg = json.loads((BUNDLE_DIR / "policy_config_v2.json").read_text(encoding="utf-8"))
    cuda_ok = bool(torch.cuda.is_available())
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "CPU"
    return {
        "adapter_version": ADAPTER_VERSION,
        "bundle_dir": str(BUNDLE_DIR),
        "bundle_version": manifest.get("bundle_version"),
        "schema_version": manifest.get("schema_version"),
        "manifest": manifest,
        "model_config": model_cfg,
        "calibration_config": cal_cfg,
        "policy_config": policy_cfg,
        "cuda_available": cuda_ok,
        "compute_device": gpu_name,
        "torch_version": torch.__version__,
    }


def list_verified_local_samples() -> list[dict[str, Any]]:
    """Curated local benchmark files available on disk for quick batch evaluation."""
    candidates = [
        {
            "label": "W2_25_10s_real.npy (Cond 2 · 磨损 · 25 Hz · 10s 示例)",
            "path": REPO_ROOT / "FINAL_RESEARCH_STAGE/examples/W2_25_10s_real.npy",
            "speed_hz": 25.0,
            "sample_rate_hz": 48000,
        },
        {
            "label": "W2_25.MAT (Cond 2 · 磨损 · 25 Hz · 301s 测试集)",
            "path": REPO_ROOT / "data/wt_split/test/wear/W2_25.MAT",
            "speed_hz": 25.0,
            "sample_rate_hz": 48000,
        },
        {
            "label": "R2_45.MAT (Cond 2 · 齿根裂纹 · 45 Hz · 实验性高转速)",
            "path": REPO_ROOT / "phase3_unified_diagnosis/data_holdout_40_55/root_crack/2/R2_45.MAT",
            "speed_hz": 45.0,
            "sample_rate_hz": 48000,
        },
        {
            "label": "B2_25.MAT (Cond 2 · 断齿 · 25 Hz · 301s 测试集)",
            "path": REPO_ROOT / "data/wt_split/test/broken/B2_25.MAT",
            "speed_hz": 25.0,
            "sample_rate_hz": 48000,
        },
        {
            "label": "N2_25.MAT (Cond 2 · 健康 · 25 Hz · 301s 测试集)",
            "path": REPO_ROOT / "data/wt_split/test/healthy/N2_25.MAT",
            "speed_hz": 25.0,
            "sample_rate_hz": 48000,
        },
    ]
    return [c for c in candidates if c["path"].is_file()]
